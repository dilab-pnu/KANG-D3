/* ----------------------------------------------------------------------
   d3_kang_gpu.cuh -- KANG-D3 compute engine (CUDA kernels + device buffers).
   GNU General Public License version 2 (see LICENSE). Author: Huiyeol Lee, polar2251@pusan.ac.kr
   Part of KANG-D3 (https://github.com/dilab-pnu/KANG-D3).

   Shared by the LAMMPS pair style (pair_d3_kang.cu) and the standalone library
   (lib/kangd3_capi.cu, used from Python). Include d3_kang_pars.h and d3_kang_core.h first.

     host  : wrap atoms, bin them into cells, sort            (CellGrid::build)
     GPU   : pass 1 coordination numbers                      (atom_cn)
             pass 2 C6 interpolation weights per atom         (atom_weights)
             pass 3 two-body energy / force / virial, dE/dCN  (atom_vdw)
             pass 4 force / virial from the CN dependence     (atom_cnforce)
   Engine::compute leaves forces (Hartree/Bohr) and per-atom energy + virial (Hartree) in
   cell-sorted order; order()[s] is the original index of sorted atom s.
   With use_gpu = false the same per-atom functions run on the host (for tests).
------------------------------------------------------------------------- */

#ifndef KANGD3_GPU_CUH
#define KANGD3_GPU_CUH

#include <type_traits>
#include <cuda_runtime.h>
#ifdef __CUDACC__
#include <cub/cub.cuh>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cmath>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace kangd3 {

using ErrorFn = std::function<void(const std::string &)>;

inline void cuda_check(cudaError_t err, const char *what, const ErrorFn &on_error) {
    if (err != cudaSuccess) on_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(err));
}

// device array that only grows
template <typename T>
struct DevBuf {
    T *p = nullptr;
    size_t cap = 0;

    void reserve(size_t n, const ErrorFn &e) {
        if (n <= cap) return;
        if (p) cudaFree(p);
        p = nullptr;      // a failed cudaMalloc below must not leave a freed pointer behind (release() would free it again)
        cap = 0;
        const size_t want = n + n / 8 + 16;
        cuda_check(cudaMalloc(&p, want * sizeof(T)), "cudaMalloc", e);
        cap = want;
    }
    void reserve_exact(size_t n, const ErrorFn &e) {
        if (n <= cap) return;
        if (p) cudaFree(p);
        p = nullptr;
        cap = 0;
        cuda_check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc", e);
        cap = n;
    }
    void upload(const T *host, size_t n, const ErrorFn &e) {
        reserve(n, e);
        if (n) cuda_check(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy to device", e);
    }
    void upload(const std::vector<T> &v, const ErrorFn &e) { upload(v.data(), v.size(), e); }
    void upload_async(const T *host, size_t n, cudaStream_t stream, const ErrorFn &e) {
        reserve(n, e);
        if (n) cuda_check(cudaMemcpyAsync(p, host, n * sizeof(T), cudaMemcpyHostToDevice, stream),
                          "cudaMemcpyAsync to device", e);
    }
    void download(T *host, size_t n, const ErrorFn &e) {
        if (n) cuda_check(cudaMemcpy(host, p, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy to host", e);
    }
    void download_async(T *host, size_t n, cudaStream_t stream, const ErrorFn &e) {
        if (n) cuda_check(cudaMemcpyAsync(host, p, n * sizeof(T), cudaMemcpyDeviceToHost, stream),
                          "cudaMemcpyAsync to host", e);
    }
    void release() {
        if (p) cudaFree(p);
        p = nullptr;
        cap = 0;
    }
};

// host array using page-locked (pinned) memory when GPU transfers are active, plain heap otherwise
template <typename T>
struct HostBuf {
    T *p = nullptr;
    size_t sz = 0;
    size_t cap = 0;
    bool is_pinned = false;

    HostBuf() = default;
    HostBuf(const HostBuf &) = delete;
    HostBuf &operator=(const HostBuf &) = delete;
    ~HostBuf() { release(); }

    T *data() { return p; }
    const T *data() const { return p; }
    size_t size() const { return sz; }
    T *begin() { return p; }
    T *end() { return p + sz; }
    const T *begin() const { return p; }
    const T *end() const { return p + sz; }
    T &operator[](size_t i) { return p[i]; }
    const T &operator[](size_t i) const { return p[i]; }
    void clear() { sz = 0; }

    void resize(size_t n, bool want_pinned, const ErrorFn &e) {
        if (n == 0) { sz = 0; return; }
        if (n <= cap && is_pinned == want_pinned) { sz = n; return; }
        release();
        const size_t want = n + n / 8 + 16;
        if (want_pinned) {
            cuda_check(cudaHostAlloc(reinterpret_cast<void **>(&p), want * sizeof(T), cudaHostAllocDefault),
                       "cudaHostAlloc", e);
            is_pinned = true;
        } else {
            p = new T[want];
            is_pinned = false;
        }
        cap = want;
        sz = n;
    }
    void release() {
        if (p) {
            if (is_pinned) cudaFreeHost(p);
            else delete[] p;
        }
        p = nullptr;
        sz = 0;
        cap = 0;
        is_pinned = false;
    }
};

/* minimum resident blocks of 128 threads for the two-body kernels in single precision: a register cap of
   65536 / (128 x blocks) per thread (8 blocks: 64 registers with energy and virial, 10 blocks: 51 registers for
   forces only) raises the occupancy and was measured faster on the RTX 4090 than the compiler's choice (80 and 56
   registers); the results are bitwise the same. Double precision keeps the compiler's choice. */
template <typename R, int OPT, int CAP = 1>
struct VdwMinBlocks {
    static constexpr int value = (std::is_same<R, float>::value && CAP) ? ((OPT & kangd3::VDW_OPT_NOEV) ? 10 : 8) : 1;
};

// arrays whose element type follows the chosen precision
template <typename R>
struct DevState {
    HostArrays<R> host;
    HostBuf<Pos4<R>> pos_pin;     // pinned host staging for per-step position upload (GPU path)
    DevBuf<Pos4<R>> pos;
    DevBuf<Pos4<R>> pos_u;        // unsorted GPU staging for CellGridGPU
    DevBuf<R> offd_cn, offd_vdw, rcov, pairpar, cn, p, dp, G, dc6i, r0ab, r0c;
    DevBuf<AtmNb<R>> atm_list;    // pass 3b: neighbor lists of the resident blocks
    std::vector<R> h_cn, h_p, h_dp, h_G, h_dc6i;      // host path work arrays
    bool host_types_ready = false;
    bool types_uploaded = false;
    long dev_offsets_gen = -1;    // generation of the offsets on the device (offd_cn, offd_vdw)

    void release() {
        dev_offsets_gen = -1;
        pos_pin.release();
        pos.release(); pos_u.release(); offd_cn.release(); offd_vdw.release(); rcov.release(); pairpar.release();
        cn.release(); p.release(); dp.release(); G.release(); dc6i.release(); r0ab.release(); r0c.release(); atm_list.release();
    }
};

struct DeviceIO {
    const void *d_pos = nullptr;
    int pos_stride_atom = 3;
    int pos_stride_comp = 1;
    bool pos_fp32 = false;
    const int *d_types = nullptr;
    int type_offset = 0;            // 0 for 0-based, 1 for 1-based (LAMMPS)
    void *d_forces = nullptr;
    int force_stride_atom = 3;
    int force_stride_comp = 1;
    bool force_fp32 = false;
    bool accumulate = false;
    void *out_energy = nullptr;     // double[1] host or device
    void *out_virial = nullptr;     // double[6] host or device
    bool ev_on_device = false;
    double *d_atom_energy = nullptr;
    double *d_atom_virial = nullptr;
    int vatom_stride_atom = 6;
    int vatom_stride_comp = 1;
    bool sync_check = false;
    cudaStream_t stream = nullptr;
};

struct BoxParams {
    double orig_ang[3];
    double inv[9];
    double cellvec[9];
    int nc[3];
    int periodic[3];
};

}    // namespace kangd3

/* ---- GPU cell-list builder and device I/O kernels (zero-copy path) ---- */

__device__ __forceinline__ double kangd3_dev_nan() {
    return __longlong_as_double(0x7ff8000000000000LL);
}

template <bool POS_FP32>
__device__ __forceinline__ double kangd3_load_pos(const void *base, long long idx) {
    return POS_FP32 ? static_cast<double>(static_cast<const float *>(base)[idx])
                    : static_cast<const double *>(base)[idx];
}

template <bool POS_FP32>
__global__ void kangd3_kernel_nonperiodic_frac(int n, const void *d_pos, int psa, int psc,
                                               kangd3::BoxParams bp, double *d_frac_np, int *d_err) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long long base = static_cast<long long>(i) * psa;
    const double px = kangd3_load_pos<POS_FP32>(d_pos, base);
    const double py = kangd3_load_pos<POS_FP32>(d_pos, base + psc);
    const double pz = kangd3_load_pos<POS_FP32>(d_pos, base + 2LL * psc);
    const bool ok = isfinite(px) && isfinite(py) && isfinite(pz);
    if (!ok) atomicExch(d_err, 1);
    const double rx = ok ? (px - bp.orig_ang[0]) / kangd3::AU_TO_ANG : 0.0;
    const double ry = ok ? (py - bp.orig_ang[1]) / kangd3::AU_TO_ANG : 0.0;
    const double rz = ok ? (pz - bp.orig_ang[2]) / kangd3::AU_TO_ANG : 0.0;
    for (int d = 0; d < 3; d++) {
        if (bp.periodic[d]) continue;
        const double s = rx * bp.inv[3 * d] + ry * bp.inv[3 * d + 1] + rz * bp.inv[3 * d + 2];
        if (!isfinite(s)) {
            atomicExch(d_err, 1);
            d_frac_np[static_cast<long long>(d) * n + i] = 0.0;
        } else {
            d_frac_np[static_cast<long long>(d) * n + i] = s;
        }
    }
}

template <typename R, bool POS_FP32>
__global__ void kangd3_kernel_bin_atoms(int n, const void *d_pos, int psa, int psc,
                                        const int *d_types, int type_offset,
                                        const int *d_type_map, int nt_user,
                                        kangd3::BoxParams bp,
                                        int *d_cid_in, int *d_idx_in,
                                        kangd3::Pos4<R> *d_pos_u, int *d_cxyz_u,
                                        int *d_cell_count, int *d_err) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long long base = static_cast<long long>(i) * psa;
    const double px = kangd3_load_pos<POS_FP32>(d_pos, base);
    const double py = kangd3_load_pos<POS_FP32>(d_pos, base + psc);
    const double pz = kangd3_load_pos<POS_FP32>(d_pos, base + 2LL * psc);
    const long long t_raw = static_cast<long long>(d_types[i]) - type_offset;
    bool ok = isfinite(px) && isfinite(py) && isfinite(pz) && (t_raw >= 0) && (t_raw < nt_user);
    int cid = 0, ci[3] = {0, 0, 0};
    double xv[3] = {0.0, 0.0, 0.0};
    int t_elem = 0;
    if (ok) {
        t_elem = d_type_map[static_cast<int>(t_raw)];
        const double rx = (px - bp.orig_ang[0]) / kangd3::AU_TO_ANG;
        const double ry = (py - bp.orig_ang[1]) / kangd3::AU_TO_ANG;
        const double rz = (pz - bp.orig_ang[2]) / kangd3::AU_TO_ANG;
        double u[3] = {0.0, 0.0, 0.0};
        for (int d = 0; d < 3; d++) {
            double s = rx * bp.inv[3 * d] + ry * bp.inv[3 * d + 1] + rz * bp.inv[3 * d + 2];
            if (!isfinite(s)) {
                ok = false;
                break;
            }
            if (bp.periodic[d]) s -= floor(s);
            const double sc = s * bp.nc[d];
            if (!isfinite(sc)) {
                ok = false;
                break;
            }
            int c = static_cast<int>(floor(sc));
            if (c < 0) c = 0;
            if (c >= bp.nc[d]) c = bp.nc[d] - 1;
            ci[d] = c;
            u[d] = sc - c;
        }
        if (ok) {
            cid = (ci[0] * bp.nc[1] + ci[1]) * bp.nc[2] + ci[2];
            for (int k = 0; k < 3; k++)
                xv[k] = u[0] * bp.cellvec[k] + u[1] * bp.cellvec[3 + k] + u[2] * bp.cellvec[6 + k];
        }
    }
    if (!ok) {
        atomicExch(d_err, 1);
        cid = 0;
        ci[0] = ci[1] = ci[2] = 0;
        xv[0] = xv[1] = xv[2] = 0.0;
        t_elem = 0;
    }
    d_cid_in[i] = cid;
    d_idx_in[i] = i;
    d_pos_u[i] = kangd3::Pos4<R>{static_cast<R>(xv[0]), static_cast<R>(xv[1]), static_cast<R>(xv[2]), t_elem};
    const long long cb = 3LL * i;
    d_cxyz_u[cb] = ci[0];
    d_cxyz_u[cb + 1] = ci[1];
    d_cxyz_u[cb + 2] = ci[2];
    atomicAdd(&d_cell_count[cid], 1);
}

__global__ void kangd3_kernel_set_cs1(int n, int *cell_start) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        cell_start[0] = 0;
        cell_start[1] = n;
    }
}

__global__ void kangd3_kernel_fill_ev_empty(double *d_e, double *d_v, bool use_nan) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const double val = use_nan ? kangd3_dev_nan() : 0.0;
        if (d_e) d_e[0] = val;
        if (d_v) {
            for (int c = 0; c < 6; c++) d_v[c] = val;
        }
    }
}

template <typename R>
__global__ void kangd3_kernel_gather_sorted(int n, const int *d_order,
                                            const kangd3::Pos4<R> *d_pos_u, const int *d_cxyz_u,
                                            kangd3::Pos4<R> *d_pos_s, int *d_cxyz_s) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;
    const int i = d_order[s];
    d_pos_s[s] = d_pos_u[i];
    const long long sb = 3LL * s;
    const long long ib = 3LL * i;
    d_cxyz_s[sb] = d_cxyz_u[ib];
    d_cxyz_s[sb + 1] = d_cxyz_u[ib + 1];
    d_cxyz_s[sb + 2] = d_cxyz_u[ib + 2];
}

template <bool FORCE_FP32, bool ACCUM, bool NEED_EV>
__global__ void kangd3_kernel_scatter_outputs(
    int n, const int *d_order, const double *d_f, const double *d_ev,
    void *d_forces, int fsa, int fsc,
    double *d_atom_energy, double *d_atom_virial, int vsa, int vsc,
    double *d_out_energy_dev, double *d_out_virial_dev,
    int *d_err) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;
    const int orig_i = d_order ? d_order[s] : s;
    const double fconv = kangd3::AU_TO_EV / kangd3::AU_TO_ANG;
    const double econv = kangd3::AU_TO_EV;

    const long long fb = 3LL * s;
    const double fx = d_f[fb], fy = d_f[fb + 1], fz = d_f[fb + 2];
    if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) {
        atomicCAS(d_err, 0, 2);
    } else if (d_forces) {
        const long long dst = static_cast<long long>(orig_i) * fsa;
        if constexpr (FORCE_FP32) {
            float *fo = static_cast<float *>(d_forces);
            const float vx = static_cast<float>(fx * fconv);
            const float vy = static_cast<float>(fy * fconv);
            const float vz = static_cast<float>(fz * fconv);
            if constexpr (ACCUM) {
                fo[dst] += vx; fo[dst + fsc] += vy; fo[dst + 2LL * fsc] += vz;
            } else {
                fo[dst] = vx; fo[dst + fsc] = vy; fo[dst + 2LL * fsc] = vz;
            }
        } else {
            double *fo = static_cast<double *>(d_forces);
            const double vx = fx * fconv, vy = fy * fconv, vz = fz * fconv;
            if constexpr (ACCUM) {
                fo[dst] += vx; fo[dst + fsc] += vy; fo[dst + 2LL * fsc] += vz;
            } else {
                fo[dst] = vx; fo[dst + fsc] = vy; fo[dst + 2LL * fsc] = vz;
            }
        }
    }

    if constexpr (NEED_EV) {
        const long long eb = 7LL * s;
        bool ev_ok = true;
        for (int c = 0; c < 7; c++) ev_ok = ev_ok && isfinite(d_ev[eb + c]);
        if (!ev_ok) {
            atomicCAS(d_err, 0, 2);
        } else {
            if (d_atom_energy) {
                const double ae = d_ev[eb] * econv;
                if constexpr (ACCUM) d_atom_energy[orig_i] += ae;
                else d_atom_energy[orig_i] = ae;
            }
            if (d_atom_virial) {
                const long long vd = static_cast<long long>(orig_i) * vsa;
                for (int c = 0; c < 6; c++) {
                    const double av = d_ev[eb + 1 + c] * econv;
                    if constexpr (ACCUM) d_atom_virial[vd + static_cast<long long>(c) * vsc] += av;
                    else d_atom_virial[vd + static_cast<long long>(c) * vsc] = av;
                }
            }
        }
    } else if (!ACCUM) {
        if (d_atom_energy) d_atom_energy[orig_i] = kangd3_dev_nan();
        if (d_atom_virial) {
            const long long vd = static_cast<long long>(orig_i) * vsa;
            for (int c = 0; c < 6; c++) d_atom_virial[vd + static_cast<long long>(c) * vsc] = kangd3_dev_nan();
        }
        if (s == 0) {
            if (d_out_energy_dev) d_out_energy_dev[0] = kangd3_dev_nan();
            if (d_out_virial_dev) {
                for (int c = 0; c < 6; c++) d_out_virial_dev[c] = kangd3_dev_nan();
            }
        }
    }
}

__global__ void kangd3_kernel_reduce_ev_p1(int n, const double *d_ev, double *d_part) {
    constexpr int B = 256;
    __shared__ double sh[7 * B];
    const int tid = threadIdx.x;
    double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int s = blockIdx.x * B + tid; s < n; s += gridDim.x * B) {
        const long long eb = 7LL * s;
        for (int c = 0; c < 7; c++) acc[c] += d_ev[eb + c];
    }
    for (int c = 0; c < 7; c++) sh[c * B + tid] = acc[c];
    __syncthreads();
    for (int half = B / 2; half > 0; half >>= 1) {
        if (tid < half)
            for (int c = 0; c < 7; c++) sh[c * B + tid] += sh[c * B + tid + half];
        __syncthreads();
    }
    if (tid == 0) {
        for (int c = 0; c < 7; c++) d_part[blockIdx.x * 7 + c] = sh[c * B];
    }
}

__global__ void kangd3_kernel_reduce_ev_p2(int nblk, const double *d_part, const int *d_err,
                                           double *d_ev_out, double *d_out_energy_dev,
                                           double *d_out_virial_dev, bool accumulate) {
    constexpr int B = 256;
    __shared__ double sh[7 * B];
    const int tid = threadIdx.x;
    double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int b = tid; b < nblk; b += B) {
        for (int c = 0; c < 7; c++) acc[c] += d_part[b * 7 + c];
    }
    for (int c = 0; c < 7; c++) sh[c * B + tid] = acc[c];
    __syncthreads();
    for (int half = B / 2; half > 0; half >>= 1) {
        if (tid < half)
            for (int c = 0; c < 7; c++) sh[c * B + tid] += sh[c * B + tid + half];
        __syncthreads();
    }
    if (tid == 0) {
        const double econv = kangd3::AU_TO_EV;
        for (int c = 0; c < 7; c++) d_ev_out[c] = sh[c * B] * econv;
        d_ev_out[7] = static_cast<double>(*d_err);
        if (*d_err == 0) {
            if (d_out_energy_dev) {
                if (accumulate) d_out_energy_dev[0] += d_ev_out[0];
                else d_out_energy_dev[0] = d_ev_out[0];
            }
            if (d_out_virial_dev) {
                for (int c = 0; c < 6; c++) {
                    if (accumulate) d_out_virial_dev[c] += d_ev_out[1 + c];
                    else d_out_virial_dev[c] = d_ev_out[1 + c];
                }
            }
        }
    }
}

/* ---- kernels: one thread per atom, the body is in d3_kang_core.h ---- */

// W = 1: pass 2 (weights of atom i, which need only its own CN) runs in the same kernel
template <typename R, int W>
__global__ void kangd3_kernel_cn(kangd3::View<R> v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < v.n) {
        kangd3::atom_cn(v, i);
        if (W) kangd3::atom_weights(v, i);
    }
}

template <typename R>
__global__ void kangd3_kernel_weights(kangd3::View<R> v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < v.n) kangd3::atom_weights(v, i);
}

template <typename R, int OPT, int CAP = 1>
__global__ void __launch_bounds__(128, (kangd3::VdwMinBlocks<R, OPT, CAP>::value)) kangd3_kernel_vdw(kangd3::View<R> v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < v.n) kangd3::atom_vdw<OPT>(v, i);
}

template <typename R, int NOEV = 0>
__global__ void kangd3_kernel_cnforce(kangd3::View<R> v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < v.n) kangd3::atom_cnforce<NOEV>(v, i);
}

/* ---- kernels: a group of tpa threads per atom (tpa = 1, 2, 4, ..., 512) ----
   A block holds B/tpa atoms (B = 128 threads for tpa <= 128, 512 for tpa = 256, 512).
   The tpa threads of one atom take every tpa-th cell offset of that atom and reduce their
   partial sums in shared memory with a fixed tree (no atomics, the result does not depend
   on scheduling). tpa = 128 is "kernel block"; "kernel thread" uses the one-thread kernels
   above. */

constexpr int KANGD3_BLOCK = 128;        // block size for 1 < tpa <= 128
constexpr int KANGD3_BLOCK_BIG = 512;    // block size for tpa = 256, 512 (small systems)
constexpr int KANGD3_MAX_TPA = KANGD3_BLOCK_BIG;

// Tree reduction inside each group of tpa consecutive threads; the group total ends up in
// sh[c * B + first thread of the group]. Every thread of the block must call this.
template <int B, int NACC>
__device__ void kangd3_group_reduce(double *sh, const double *acc, int tpa) {
    const int t = threadIdx.x;
    const int lane = t & (tpa - 1);
    for (int c = 0; c < NACC; c++) sh[c * B + t] = acc[c];
    __syncthreads();
    for (int half = tpa / 2; half > 0; half >>= 1) {
        if (lane < half)
            for (int c = 0; c < NACC; c++) sh[c * B + t] += sh[c * B + t + half];
        __syncthreads();
    }
}

template <typename R, int B, int W>
__global__ void __launch_bounds__(B) kangd3_kernel_cn_group(kangd3::View<R> v, int tpa) {
    __shared__ double sh[B];
    const int lane = threadIdx.x & (tpa - 1);
    const int i = blockIdx.x * (B / tpa) + threadIdx.x / tpa;
    double acc[1] = {0.0};
    if (i < v.n) acc[0] = kangd3::cn_partial(v, i, lane, tpa);
    kangd3_group_reduce<B, 1>(sh, acc, tpa);
    if (lane == 0 && i < v.n) {
        v.cn[i] = static_cast<R>(sh[threadIdx.x]);
        if (W) kangd3::atom_weights(v, i);
    }
}

template <typename R, int B, int OPT>
__global__ void __launch_bounds__(B) kangd3_kernel_vdw_group(kangd3::View<R> v, int tpa) {
    constexpr int NACC = (OPT & kangd3::VDW_OPT_NOEV) ? kangd3::VDW_NACC_NOEV : kangd3::VDW_NACC;
    __shared__ double sh[NACC * B];
    const int lane = threadIdx.x & (tpa - 1);
    const int i = blockIdx.x * (B / tpa) + threadIdx.x / tpa;
    double acc[NACC];
    for (int c = 0; c < NACC; c++) acc[c] = 0.0;
    if (i < v.n) kangd3::vdw_partial<OPT>(v, i, lane, tpa, acc);
    kangd3_group_reduce<B, NACC>(sh, acc, tpa);
    if (lane == 0 && i < v.n) {
        double tot[NACC];
        for (int c = 0; c < NACC; c++) tot[c] = sh[c * B + threadIdx.x];
        kangd3::vdw_write<OPT>(v, i, tot);
    }
}

template <typename R, int B, int NOEV = 0>
__global__ void __launch_bounds__(B) kangd3_kernel_cnforce_group(kangd3::View<R> v, int tpa) {
    constexpr int NACC = NOEV ? kangd3::CNF_NACC_NOEV : kangd3::CNF_NACC;
    __shared__ double sh[NACC * B];
    const int lane = threadIdx.x & (tpa - 1);
    const int i = blockIdx.x * (B / tpa) + threadIdx.x / tpa;
    double acc[NACC];
    for (int c = 0; c < NACC; c++) acc[c] = 0.0;
    if (i < v.n) kangd3::cnforce_partial<NOEV>(v, i, lane, tpa, acc);
    kangd3_group_reduce<B, NACC>(sh, acc, tpa);
    if (lane == 0 && i < v.n) {
        double tot[NACC];
        for (int c = 0; c < NACC; c++) tot[c] = sh[c * B + threadIdx.x];
        kangd3::cnforce_write<NOEV>(v, i, tot);
    }
}

/* The same tree for groups that fit into one warp (tpa <= 32), with register shuffles instead of shared memory.
   The additions are those of kangd3_group_reduce in the same order (bitwise identical result in lane 0); the kernels
   below need no shared memory, which otherwise limits the number of resident blocks. */
template <int NACC>
__device__ void kangd3_warp_reduce(double *acc, int tpa) {
    for (int half = tpa / 2; half > 0; half >>= 1)
        for (int c = 0; c < NACC; c++) acc[c] += __shfl_down_sync(0xffffffffu, acc[c], half);
}

template <typename R, int B, int W>
__global__ void __launch_bounds__(B) kangd3_kernel_cn_warp(kangd3::View<R> v, int tpa) {
    const int lane = threadIdx.x & (tpa - 1);
    const int i = blockIdx.x * (B / tpa) + threadIdx.x / tpa;
    double acc[1] = {0.0};
    if (i < v.n) acc[0] = kangd3::cn_partial(v, i, lane, tpa);
    kangd3_warp_reduce<1>(acc, tpa);
    if (lane == 0 && i < v.n) {
        v.cn[i] = static_cast<R>(acc[0]);
        if (W) kangd3::atom_weights(v, i);
    }
}

template <typename R, int B, int OPT, int CAP = 1>
__global__ void __launch_bounds__(B, (kangd3::VdwMinBlocks<R, OPT, CAP>::value)) kangd3_kernel_vdw_warp(kangd3::View<R> v, int tpa) {
    constexpr int NACC = (OPT & kangd3::VDW_OPT_NOEV) ? kangd3::VDW_NACC_NOEV : kangd3::VDW_NACC;
    const int lane = threadIdx.x & (tpa - 1);
    const int i = blockIdx.x * (B / tpa) + threadIdx.x / tpa;
    double acc[NACC];
    for (int c = 0; c < NACC; c++) acc[c] = 0.0;
    if (i < v.n) kangd3::vdw_partial<OPT>(v, i, lane, tpa, acc);
    kangd3_warp_reduce<NACC>(acc, tpa);
    if (lane == 0 && i < v.n) kangd3::vdw_write<OPT>(v, i, acc);
}

template <typename R, int B, int NOEV = 0>
__global__ void __launch_bounds__(B) kangd3_kernel_cnforce_warp(kangd3::View<R> v, int tpa) {
    constexpr int NACC = NOEV ? kangd3::CNF_NACC_NOEV : kangd3::CNF_NACC;
    const int lane = threadIdx.x & (tpa - 1);
    const int i = blockIdx.x * (B / tpa) + threadIdx.x / tpa;
    double acc[NACC];
    for (int c = 0; c < NACC; c++) acc[c] = 0.0;
    if (i < v.n) kangd3::cnforce_partial<NOEV>(v, i, lane, tpa, acc);
    kangd3_warp_reduce<NACC>(acc, tpa);
    if (lane == 0 && i < v.n) kangd3::cnforce_write<NOEV>(v, i, acc);
}

/* ---- pass 3b: three-body (ATM) term ----
   One thread block per resident atom (grid-stride over atoms). The block first builds the list of
   neighbors of atom i inside the ATM cutoff (the order is fixed by the thread and offset indices, so the
   result does not depend on scheduling), then the threads take the first neighbor a of each triple and
   loop over the second neighbor b > a, which is read from a tile in shared memory. The block
   total is formed with the fixed reduction tree of the other kernels (no atomics, deterministic). */
constexpr int KANGD3_ATM_B = 128;      // threads per block
constexpr int KANGD3_ATM_T = 128;      // neighbors per shared-memory tile

template <typename R>
__global__ void kangd3_kernel_atm_count(kangd3::View<R> v, unsigned long long *maxcnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < v.n) atomicMax(maxcnt, kangd3::atm_gather<R, false>(v, i, 0, 1, nullptr, 0));
}

template <typename R, int NOEV = 0>
__global__ void __launch_bounds__(KANGD3_ATM_B) kangd3_kernel_atm(kangd3::View<R> v, kangd3::AtmNb<R> *scratch, int cap) {
    constexpr int NACC = NOEV ? kangd3::ATM_NACC_NOEV : kangd3::ATM_NACC;
    __shared__ kangd3::AtmNb<R> tile[KANGD3_ATM_T];
    __shared__ double sh[NACC * KANGD3_ATM_B];
    __shared__ unsigned long long pre[KANGD3_ATM_B];
    __shared__ int total;
    const int tid = threadIdx.x;
    const unsigned long long cap64 = static_cast<unsigned long long>(cap);
    kangd3::AtmNb<R> *list = scratch + static_cast<size_t>(blockIdx.x) * cap;
    for (int i = blockIdx.x; i < v.n; i += gridDim.x) {
        pre[tid] = kangd3::atm_gather<R, false>(v, i, tid, KANGD3_ATM_B, nullptr, 0);
        __syncthreads();
        if (tid == 0) {
            unsigned long long s = 0;
            for (int k = 0; k < KANGD3_ATM_B; k++) { const unsigned long long c = pre[k]; pre[k] = s; s += c; }
            total = static_cast<int>(min(s, cap64));
        }
        __syncthreads();
        kangd3::atm_gather<R, true>(v, i, tid, KANGD3_ATM_B, list, pre[tid], cap64);
        __syncthreads();
        const int n = total;
        double acc[NACC];
        for (int c = 0; c < NACC; c++) acc[c] = 0.0;
        for (int b0 = 0; b0 < n; b0 += KANGD3_ATM_T) {
            const int nt = min(KANGD3_ATM_T, n - b0);
            if (tid < nt) tile[tid] = list[b0 + tid];
            __syncthreads();
            for (int a = tid; a < b0 + nt; a += KANGD3_ATM_B) {
                const kangd3::AtmNb<R> A = list[a];
                const R sr_a = static_cast<R>(kangd3::ATM_SR9) * A.r0c_it;
                const int mj = v.mxc[A.t];
                R pa[kangd3::MAXC];
                for (int k = 0; k < kangd3::MAXC; k++) pa[k] = v.p[A.j * kangd3::MAXC + k];
                R part[NACC];
                for (int c = 0; c < NACC; c++) part[c] = 0;
                for (int bb = max(a + 1 - b0, 0); bb < nt; bb++)
                    kangd3::atm_triple<R, R, NOEV>(v, A, tile[bb], pa, sr_a, mj, part);
                for (int c = 0; c < NACC; c++) acc[c] += part[c];
            }
            __syncthreads();
        }
        kangd3_group_reduce<KANGD3_ATM_B, NACC>(sh, acc, KANGD3_ATM_B);
        if (tid == 0) {
            double tot[NACC];
            for (int c = 0; c < NACC; c++) tot[c] = sh[c * KANGD3_ATM_B];
            kangd3::atm_write<NOEV>(v, i, tot);
        }
        __syncthreads();
    }
}

namespace kangd3 {

class Engine {
  public:
    // ---- settings (set before compute) ----
    double rthr = (50.2 / AU_TO_ANG) * (50.2 / AU_TO_ANG);    // squared cutoffs, Bohr^2
    double cnthr = (20.0 / AU_TO_ANG) * (20.0 / AU_TO_ANG);
    Damping dmp;
    bool dmp_set = false;
    int use_fp64 = 0;
    int kernel_mode = 2;          // 0 = thread, 1 = block (128 per atom), 2 = auto
    int tpa_fixed = 0;            // threads per atom (0 = from kernel_mode)
    double cell_width_bohr = -1;  // <= 0: automatic (see cell_tune)
    // cell width when none is given: with kernel auto on the GPU the widths {0.5, 0.4, 0.25} x
    // max(CN cutoff, WREF * dispersion cutoff) (WREF = 21.1670904 / 50.2021628) are timed one after
    // the other (each with its own threads-per-atom measurement) and the fastest is kept;
    // cell_tune = 0 or any other kernel setting: 0.5 x wbase() (half the CN cutoff for default cutoffs).
    int cell_tune = 1;
    // per-atom pruning of neighbor cells in pass 3 (same results): 0 off, 1 on, 2 auto = on, except
    // that kernel auto times it off and on after its other choices and keeps it off where that is
    // more than 2 % faster (small boxes)
    int prune = 2;
    // kernel auto: 1 = measure again when the time per call drifts by more than 15 % (the structure
    // changed: melting, deposition, ...), at most once every 500 calls
    int retune = 1;
    long nretune = 0;
    int fast_math = 1;            // 1: BJ pair term without sqrt (results change in the last digits)
    int atm = 0;                  // 1: add the three-body (ATM) term
    double rthr3 = 0.0;           // ATM squared cutoff, Bohr^2 (must not exceed cnthr)
    int atm_cap_last = 0;         // largest neighbor list of the last ATM pass
    long dev_offk_gen = -1;
    bool timing = false;
    bool use_gpu = true;          // false: run the same functions on the host (tests)
    ErrorFn on_error = [](const std::string &m) { throw std::runtime_error("d3/kang: " + m); };

    // ---- results of the last compute, in cell-sorted order ----
    HostBuf<double> f_host;       // [3n] Hartree/Bohr (pinned on GPU path)
    HostBuf<double> ev_host;      // [7n] energy, virial xx yy zz xy xz yz (Hartree); empty if need_ev = false
    // false: the caller does not use energy and virial in this call (a LAMMPS step without
    // energy/virial output); they are not copied to the host, ev_host stays empty
    bool need_ev = true;
    const std::vector<int> &order() const { return grid.order; }
    int tpa_used = 0;
    long gpu_threads = 0;
    long gpu_threads_hw = 0;
    int tuned_tpa = 0;            // kernel auto: value chosen by the measurement (0 = not yet)
    void reset_tuning() {         // clear all auto-tuner state so the next call measures cleanly
        tune_n = 0;
        tune_noff = 0;
        tuned_tpa = 0;
        trial = 0;
        climb_dir = 0;
        cand.clear();
        cand_ms.clear();
        wcur = 0;
        wtuning = false;
        w_skip_finest = false;
        tune_force = false;
        tune_adopt = false;
        for (int j = 0; j < KANGD3_NW; j++) {
            w_ms[j] = W_UNSET;
            w_tpa[j] = 0;
            for (int d = 0; d < 3; d++) w_nc[j][d] = 0;
        }
        warm_left = 0.0;
        warm_calls_left = 0;
        pt_left = 0;
        pt_ms[0] = pt_ms[1] = 0.0f;
        prune_choice = 1;
        mb_left = 0;
        mb_ms[0] = mb_ms[1] = 0.0f;
        vdw_cap_choice = 1;
        mon_calls = 0;
        mon_ema = 0.0f;
        mon_ref = 0.0f;
        tune_ev = -1;
        ev_mismatch_streak = 0;
        warm_ev_cnt[0] = warm_ev_cnt[1] = 0;
        mon_pending = false;
        mon_pending_ev = 0;
        grid.reset_nonperiodic_cache();
    }
    void invalidate_device() {
        sf.types_uploaded = sd.types_uploaded = false;
        sf.dev_offsets_gen = sd.dev_offsets_gen = -1;
        dev_offk_gen = -1;
        type_map_uploaded = false;
    }
    bool tuning() const { return tuning_now(); }
    double tuned_cell_width_ang() const { return current_width() * AU_TO_ANG; }
    int tuned_prune() const { return prune_now(); }
    int tuned_vdw_cap() const { return vdw_cap_now(); }
    long offsets_gen() const { return grid.offsets_gen; }
    std::string tune_log;         // kernel auto: candidates and their times

    // ---- timing (seconds): host build, upload, 4 passes, download ----
    // calls made while kernel auto is still timing its candidates are not added to t/ncalls
    // (they would mix in the slower candidates); they are counted in ntune_calls/t_tune.
    double t[7] = {0, 0, 0, 0, 0, 0, 0};
    double t_atm = 0.0;           // ATM pass (not part of t[5], "CN force")
    double t_atm_call = 0.0;      // ATM time of the call in progress
    long ncalls = 0;
    long ntune_calls = 0;
    long dev_mem_used_mib = -1;   // device memory in use (all processes) after the first GPU call
    double t_tune = 0.0;
    long noff_cn_last = 0, noff_vdw_last = 0;
    int nc_last[3] = {0, 0, 0};

    ~Engine() { release(); }

    bool set_damping(int damping, const std::string &functional) {
        dmp_set = kangd3::set_damping(damping, functional, dmp);
        sf.host_types_ready = sd.host_types_ready = false;
        sf.types_uploaded = sd.types_uploaded = false;
        return dmp_set;
    }

    // atomic number of each atom type (type index = position in Z); duplicate elements share one internal slot
    void set_elements(const std::vector<int> &Z) {
        if (Z.empty()) throw std::runtime_error("no elements given");
        if (Z.size() > static_cast<size_t>(INT_MAX)) throw std::runtime_error("too many element types");
        std::vector<int> unique_Z;
        std::vector<int> tmap(Z.size(), 0);
        for (size_t i = 0; i < Z.size(); i++) {
            const int z = Z[i];
            if (z < 1 || z > MAX_ELEM)
                throw std::runtime_error("atomic number " + std::to_string(z) + " not supported (1-94)");
            int idx = -1;
            for (size_t u = 0; u < unique_Z.size(); u++) {
                if (unique_Z[u] == z) { idx = static_cast<int>(u); break; }
            }
            if (idx < 0) {
                idx = static_cast<int>(unique_Z.size());
                unique_Z.push_back(z);
            }
            tmap[i] = idx;
        }
        const int prev_unique = tp.nt;
        load_type_pars(unique_Z, tp);
        nt_user = static_cast<int>(Z.size());
        type_map = std::move(tmap);
        types_ready = true;
        sf.host_types_ready = sd.host_types_ready = false;
        sf.types_uploaded = sd.types_uploaded = false;
        type_map_uploaded = false;
        if (prev_unique > 0 && prev_unique != tp.nt) reset_tuning();
    }
    bool ready() const { return types_ready && dmp_set; }

    // threads the GPU keeps resident for the two-body kernel (for kernel auto)
    void init_device() {
        if (!use_gpu) return;
        int ndev = 0;
        cuda_check(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount", on_error);
        if (ndev == 0) on_error("no CUDA device found");
        int dev = 0, sms = 0, per_sm = 0, nblk = 0;
        cuda_check(cudaGetDevice(&dev), "cudaGetDevice", on_error);
        if (gpu_dev >= 0 && gpu_dev != dev) {
            release();
            invalidate_device();
            reset_tuning();
            dev_mem_used_mib = -1;
        }
        cuda_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "cudaDeviceGetAttribute", on_error);
        cuda_check(cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev),
                   "cudaDeviceGetAttribute", on_error);
        if (use_fp64)
            cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nblk, kangd3_kernel_vdw_warp<double, KANGD3_BLOCK, 0, 1>,
                                                                     KANGD3_BLOCK, 0), "cudaOccupancy", on_error);
        else
            cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nblk, kangd3_kernel_vdw_warp<float, KANGD3_BLOCK, 0, 1>,
                                                                     KANGD3_BLOCK, 0), "cudaOccupancy", on_error);
        const int resident = (nblk > 0) ? std::min(per_sm, nblk * KANGD3_BLOCK) : per_sm;
        gpu_sms = std::max(sms, 1);
        gpu_threads = static_cast<long>(sms) * resident;
        gpu_threads_hw = static_cast<long>(sms) * per_sm;
        gpu_dev = dev;
    }

    /* smallest power of two (1..KANGD3_MAX_TPA) with n * tpa >= thr */
    static int tpa_for_threads(int n, long thr) {
        int tpa = 1;
        while (tpa < KANGD3_MAX_TPA && static_cast<long>(n) * tpa < thr) tpa *= 2;
        return tpa;
    }
    /* first guess for kernel auto: occupancy-based lower anchor b_low */
    int occupancy_tpa(int n) const { return tpa_for_threads(n, gpu_threads); }

    /* threads per atom for the next call. fixed / thread (1) / block (128), or kernel auto
       (dual-anchor step expansion): seeds initial candidates around b_low = tpa_for_threads(n, gpu_threads)
       (and uses {b_low/4, b_low/2, b_low, b_high, 2*b_high} when b_high > 2 * b_low in low-occupancy
       regimes such as fp64), times each for TUNE_REP calls (discarding the first after WARM_MS warm-up),
       then expands outward by 2x or 1/2x while an endpoint improves by >= 2%. */
    int choose_tpa(int n, long noff) {
        if (tpa_fixed > 0) return tpa_fixed;
        if (kernel_mode == 0) return 1;
        if (kernel_mode == 1) return KANGD3_BLOCK;
        if (!use_gpu) return 1;
        const bool same = tune_n > 0 && std::abs(n - tune_n) <= tune_n / 10 &&
                          std::abs(noff - tune_noff) <= tune_noff / 10;
        if (tune_adopt) {             // width measurement finished: keep its threads per atom
            tune_adopt = false;
            tune_n = n;
            tune_noff = noff;
            return tuned_tpa;
        }
        if (!same || tune_force) {
            if (!tune_force) {                         // new system
                warm_left = WARM_MS;                   // let the GPU warm up before timing
                warm_calls_left = WARM_MAX_CALLS;
                pt_left = 0;
                prune_choice = 1;
                mb_left = 0;
                mb_ms[0] = mb_ms[1] = 0.0f;
                vdw_cap_choice = 1;
                mon_calls = 0;
                tune_ev = -1;
                ev_mismatch_streak = 0;
                warm_ev_cnt[0] = warm_ev_cnt[1] = 0;
            }
            if (!tune_force && width_tunable()) {      // new system: time all cell widths again
                wtuning = true;
                wcur = 0;
                w_skip_finest = false;
                for (int j = 0; j < KANGD3_NW; j++) w_ms[j] = W_UNSET;
            }
            tune_force = false;
            if (wtuning)
                for (int d = 0; d < 3; d++) w_nc[wcur][d] = grid.nc[d];
            tune_n = n;
            tune_noff = noff;
            tuned_tpa = 0;
            cand.clear();
            cand_ms.clear();
            climb_dir = 0;
            const int b_low = tpa_for_threads(n, gpu_threads);
            if (atm) {
                // ATM uses fixed KANGD3_ATM_B blocks and dominates runtime; avoid sweeping 2-body tpa
                cand.push_back(b_low);
            } else {
                const int b_high = tpa_for_threads(n, gpu_threads_hw);
                const bool dual = (b_high > b_low * 2);
                for (int t = 1; t <= KANGD3_MAX_TPA; t *= 2) {
                    const bool in_low = dual
                        ? (t == b_low / 4 || t == b_low / 2 || t == b_low)
                        : (t == b_low / 2 || t == b_low || t == b_low * 2);
                    const bool in_high = dual && (t == b_high || t == b_high * 2);
                    if (in_low || in_high) cand.push_back(t);
                }
            }
            cand_ms.assign(cand.size(), 0.0f);
            trial = 0;
        }
        if (tuned_tpa > 0) return tuned_tpa;
        if (warm_left > 0) return cand[cand.size() / 2];
        return cand[trial / TUNE_REP];
    }
    int ntypes() const { return nt_user; }
    int nunique_elements() const { return tp.nt; }

    /* x: positions [3n] in Angstrom, type0: 0-based types [n], lat: lattice rows a, b, c in
       Angstrom, origin: box origin in Angstrom, periodic: flags per lattice direction */
    void compute(int n, const double *x, const int *type0, const double *lat, const double *origin,
                 const int *periodic) {
        if (!dmp_set) on_error("elements or damping not set");
        if (n == 0) {
            f_host.clear();
            ev_host.clear();
            return;
        }
        if (!types_ready) on_error("elements or damping not set");
        if (use_gpu) {
            int cur_dev = -1;
            cuda_check(cudaGetDevice(&cur_dev), "cudaGetDevice", on_error);
            if (cur_dev != gpu_dev) init_device();
        }
        if (use_fp64) compute_impl<double>(n, x, type0, lat, origin, periodic);
        else compute_impl<float>(n, x, type0, lat, origin, periodic);
    }

    /* Zero-copy device-pointer entry point (GPU mode only). */
    void compute_device(int n, const DeviceIO &io, const double *lat, const double *origin, const int *periodic) {
        if (!use_gpu) on_error("compute_device requires GPU mode");
        if (!dmp_set) on_error("elements or damping not set");
        if (n < 0 || static_cast<long long>(n) * MAXC > INT_MAX) on_error("atom count out of range");
        if (!std::isfinite(rthr) || !std::isfinite(cnthr) || !(rthr > 0.0) || !(cnthr > 0.0))
            on_error("cutoffs must be finite and positive");
        if (n == 0) {
            if (!io.accumulate && (io.out_energy || io.out_virial)) {
                if (io.ev_on_device) {
                    kangd3_kernel_fill_ev_empty<<<1, 1, 0, io.stream>>>(
                        static_cast<double *>(io.out_energy), static_cast<double *>(io.out_virial), !need_ev);
                    cuda_check(cudaGetLastError(), "launch of kangd3_kernel_fill_ev_empty", on_error);
                } else {
                    const double val = need_ev ? 0.0 : std::nan("");
                    if (io.out_energy) *static_cast<double *>(io.out_energy) = val;
                    if (io.out_virial) {
                        double *hv = static_cast<double *>(io.out_virial);
                        for (int c = 0; c < 6; c++) hv[c] = val;
                    }
                }
            }
            return;
        }
        if (!types_ready) on_error("elements or damping not set");
        int cur_dev = -1;
        cuda_check(cudaGetDevice(&cur_dev), "cudaGetDevice", on_error);
        if (cur_dev != gpu_dev) init_device();
        if (use_fp64) compute_device_impl<double>(n, io, lat, origin, periodic);
        else compute_device_impl<float>(n, io, lat, origin, periodic);
    }

    void release() {
        int prev_dev = -1;
        const bool switch_dev = gpu_dev >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != gpu_dev;
        if (switch_dev) cudaSetDevice(gpu_dev);
        dev_offk_gen = -1;
        mon_pending = false;
        mon_pending_ev = 0;
        f_host.release(); ev_host.release();
        h_np_buf.release(); h_ev_ret.release(); h_err_ret.release(); h_atm_cap.release();
        cxyz.release(); d_cxyz_u.release(); cell_start.release(); offk_cn.release(); offk_vdw.release(); mxc.release(); atm_maxcnt.release();
        d_type_map.release(); type_map_uploaded = false;
        d_cid_in.release(); d_cid_out.release(); d_idx_in.release(); d_order.release(); d_cell_count.release(); d_err.release();
        d_cub_temp.release(); d_frac_np.release(); d_fminmax.release(); d_ev_part.release(); d_ev_out.release();
        c6ref.release(); cnref.release(); f.release(); ev.release();
        sf.release(); sd.release();
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        ev0 = ev1 = nullptr;
        gpu_dev = -1;
        gpu_sms = 1;
        if (switch_dev) cudaSetDevice(prev_dev);
    }

  private:
    int gpu_dev = -1;
    int gpu_sms = 1;
    // kernel auto measurement
    int tune_n = 0;
    long tune_noff = 0;
    int trial = 0;
    int climb_dir = 0;
    std::vector<int> cand;
    std::vector<float> cand_ms;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;

    // cell width measurement (outer loop around the threads-per-atom measurement)
    // base grid {0.5, 0.4, 0.25}; conditional monotonic extension to 0.20 when 0.25 beats {0.5, 0.4} by >= 2% (!atm)
    static constexpr int KANGD3_NW_BASE = 3;
    static constexpr int KANGD3_NW = 4;
    static constexpr float W_UNSET = 1.0e30f;
    static constexpr double wfac[KANGD3_NW] = {0.5, 0.4, 0.25, 0.20};     // x wbase(); the first one is the fallback
    /* base of the cell width: the CN cutoff, but at least WREF x the dispersion cutoff, so that a short CN cutoff
       does not shrink the cells of the dispersion pass (WREF keeps the widths of the default cutoffs unchanged) */
    static constexpr double WREF = 21.1670904 / 50.2021628;
    int wcur = 0;                 // candidate in use
    bool wtuning = false;         // candidates are being timed
    bool w_skip_finest = false;   // true when wfac = 0.20 conditional expansion is skipped
    bool tune_force = false;      // start a threads-per-atom measurement for candidate wcur
    bool tune_adopt = false;      // measurement finished: take tuned_tpa as it is
    float w_ms[KANGD3_NW] = {W_UNSET, W_UNSET, W_UNSET, W_UNSET};
    int w_tpa[KANGD3_NW] = {0, 0, 0, 0};
    int w_nc[KANGD3_NW][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}};

    double wbase() const { return std::max(std::sqrt(cnthr), WREF * std::sqrt(rthr)); }
    /* kernel auto is still timing candidates (threads per atom, cell width, pruning, or VdwMinBlocks cap) */
    bool tuning_now() const {
        return use_gpu && kernel_mode == 2 && tpa_fixed == 0 && (tuned_tpa == 0 || pt_left > 0 || mb_left > 0 || wtuning);
    }
    bool width_tunable() const {
        return cell_tune && use_gpu && cell_width_bohr <= 0.0 && kernel_mode == 2 && tpa_fixed == 0;
    }
    double current_width() const {
        return (cell_width_bohr > 0.0) ? cell_width_bohr : wfac[wcur] * wbase();
    }
    /* candidate wcur is done: go to the next one that has no time yet, or keep the fastest */
    void advance_width() {
        int next = -1;
        for (int j = 0; j < KANGD3_NW_BASE && next < 0; j++)
            if (w_ms[j] >= W_UNSET) next = j;
        if (next >= 0) {
            wcur = next;
            tuned_tpa = 0;
            tune_force = true;
            return;
        }
        if (w_ms[KANGD3_NW_BASE] >= W_UNSET && !w_skip_finest) {
            const float best_coarse = std::min(w_ms[0], w_ms[1]);
            if (!atm && w_ms[2] < 0.98f * best_coarse) {
                wcur = KANGD3_NW_BASE;
                tuned_tpa = 0;
                tune_force = true;
                return;
            }
            w_skip_finest = true;
        }
        int best = 0;
        for (int j = 1; j < KANGD3_NW; j++)
            if (w_ms[j] < W_UNSET && w_ms[j] < w_ms[best]) best = j;
        tune_log = "kernel auto, " + std::to_string(tune_n) + " atoms: ";
        bool first_entry = true;
        for (int j = 0; j < KANGD3_NW; j++) {
            if (w_ms[j] >= W_UNSET) continue;
            if (!first_entry) tune_log += ", ";
            first_entry = false;
            tune_log += "cell " + std::to_string(wfac[j] * wbase() * AU_TO_ANG).substr(0, 5) + " A " +
                        std::to_string(w_ms[j]).substr(0, 6) + " ms (" + std::to_string(w_tpa[j]) + " thr/atom)";
        }
        wcur = best;
        tuned_tpa = w_tpa[best];
        tune_log += " -> cell " + std::to_string(wfac[best] * wbase() * AU_TO_ANG).substr(0, 5) + " A, " +
                    std::to_string(tuned_tpa) + " thr/atom";
        wtuning = false;
        tune_force = false;
        tune_adopt = true;
        start_prune_trial();
    }
    /* true if the grid just built for candidate wcur equals the grid of a candidate that has
       been timed already (small boxes): its result is copied and the next candidate is taken */
    bool width_duplicate() {
        if (!wtuning || !tune_force) return false;
        for (int k = 0; k < KANGD3_NW; k++) {
            if (k == wcur || w_ms[k] >= W_UNSET) continue;
            if (w_nc[k][0] != grid.nc[0] || w_nc[k][1] != grid.nc[1] || w_nc[k][2] != grid.nc[2]) continue;
            w_ms[wcur] = w_ms[k] * 1.0001f;      // a tie goes to the candidate that was timed
            w_tpa[wcur] = w_tpa[k];
            advance_width();
            return true;
        }
        return false;
    }

    /* the first WARM_MS of GPU time after a change of the system are not used for the decision:
       a short first candidate would otherwise be timed while the GPU is still at idle clocks */
    static constexpr double WARM_MS = 40.0;
    static constexpr int WARM_MAX_CALLS = 40;
    static constexpr int TUNE_REP = 4;
    double warm_left = 0.0;
    int warm_calls_left = 0;

    // prune off / on trial (prune = 2) after threads per atom and cell width are chosen
    int pt_left = 0;              // calls left: first TUNE_REP with prune off, then TUNE_REP with it on
    float pt_ms[2] = {0.0f, 0.0f};
    int prune_choice = 1;
    // VdwMinBlocks cap trial (B1): compare CAP = 0 (compiler choice, 1) vs CAP = 1 (8/10 blocks/SM) for fp32, tpa <= 32
    int mb_left = 0;
    float mb_ms[2] = {0.0f, 0.0f};
    int vdw_cap_choice = 1;
    void start_mb_trial() {
        if (!use_gpu || use_fp64 || atm || kernel_mode != 2 || tpa_fixed != 0 || tuned_tpa <= 0 || tuned_tpa > 32)
            return;
        mb_left = 2 * TUNE_REP;
        mb_ms[0] = mb_ms[1] = 0.0f;
    }
    int vdw_cap_now() const {
        if (use_fp64 || kernel_mode != 2 || tpa_fixed != 0) return 1;
        if (mb_left > 0) return (mb_left > TUNE_REP) ? 0 : 1;
        return vdw_cap_choice;
    }
    void start_prune_trial() {
        if (prune != 2) {
            start_mb_trial();
            return;
        }
        pt_left = 2 * TUNE_REP;
        pt_ms[0] = pt_ms[1] = 0.0f;
    }
    int prune_now() const {
        if (prune != 2) return prune;
        if (pt_left > 0) return pt_left > TUNE_REP ? 0 : 1;
        return prune_choice;
    }
    // drift monitor of the chosen setting (tracks the same need_ev regime as autotuning)
    long mon_calls = 0;
    float mon_ema = 0.0f, mon_ref = 0.0f;
    int tune_ev = -1;             // latched need_ev (0 or 1) for the active tuning/monitoring regime
    int ev_mismatch_streak = 0;   // consecutive mismatched-need_ev calls
    int warm_ev_cnt[2] = {0, 0};  // need_ev counts observed during warm-up (selects majority regime)
    bool mon_pending = false;     // async steady-state monitor event recorded on ev0/ev1
    int mon_pending_ev = 0;
    void monitor(float ms, int cur_ev) {
        if (!retune || tuned_tpa == 0) return;
        if (tune_ev >= 0 && cur_ev != tune_ev) {
            // ignore isolated thermo/E+V steps; trigger clean retune on a sustained regime switch
            if (++ev_mismatch_streak >= 8) {
                reset_tuning();
                nretune++;
            }
            return;
        }
        ev_mismatch_streak = 0;
        mon_ema = (mon_calls == 0) ? ms : 0.95f * mon_ema + 0.05f * ms;
        if (++mon_calls == 50) mon_ref = mon_ema;
        if (mon_calls > 500 && std::fabs(mon_ema - mon_ref) > 0.15f * mon_ref) {
            reset_tuning();       // the next call starts a fresh measurement from wcur = 0
            nretune++;
        }
    }

    void record_trial(float ms, int cur_ev) {
        if (tuned_tpa > 0 && pt_left > 0) {
            if (tune_ev < 0) tune_ev = cur_ev;
            if (cur_ev != tune_ev) {
                if (++ev_mismatch_streak >= 8) reset_tuning();   // sustained regime switch: restart cleanly
                return;
            }
            ev_mismatch_streak = 0;
            const int on = pt_left > TUNE_REP ? 0 : 1;
            if ((pt_left - 1) % TUNE_REP != TUNE_REP - 1) pt_ms[on] += ms / (TUNE_REP - 1);   // first call after the switch not counted
            if (--pt_left == 0) {
                prune_choice = (pt_ms[0] < 0.98f * pt_ms[1]) ? 0 : 1;
                tune_log += "; prune off " + std::to_string(pt_ms[0]).substr(0, 6) + " ms, on " +
                            std::to_string(pt_ms[1]).substr(0, 6) + " ms -> " + (prune_choice ? "on" : "off");
                start_mb_trial();
            }
            return;
        }
        if (tuned_tpa > 0 && mb_left > 0) {
            if (tune_ev < 0) tune_ev = cur_ev;
            if (cur_ev != tune_ev) {
                if (++ev_mismatch_streak >= 8) reset_tuning();
                return;
            }
            ev_mismatch_streak = 0;
            const int cap = (mb_left > TUNE_REP) ? 0 : 1;
            if ((mb_left - 1) % TUNE_REP != TUNE_REP - 1) mb_ms[cap] += ms / (TUNE_REP - 1);
            if (--mb_left == 0) {
                vdw_cap_choice = (mb_ms[0] < 0.98f * mb_ms[1]) ? 0 : 1;
                tune_log += "; vdw_cap off " + std::to_string(mb_ms[0]).substr(0, 6) + " ms, on " +
                            std::to_string(mb_ms[1]).substr(0, 6) + " ms -> " + (vdw_cap_choice ? "on" : "off");
            }
            return;
        }
        if (tuned_tpa > 0 || cand.empty()) return;
        if (warm_left > 0.0) {
            warm_ev_cnt[cur_ev ? 1 : 0]++;
            warm_left -= ms;
            if (--warm_calls_left <= 0) warm_left = 0.0;
            if (warm_left <= 0.0 && tune_ev < 0)
                tune_ev = (warm_ev_cnt[1] > warm_ev_cnt[0]) ? 1 : 0;
            return;
        }
        if (tune_ev < 0) tune_ev = cur_ev;
        if (cur_ev != tune_ev) {
            if (++ev_mismatch_streak >= 8) reset_tuning();       // sustained regime switch: restart cleanly
            return;
        }
        ev_mismatch_streak = 0;
        // each candidate runs TUNE_REP calls in a row, as in production; the first one after the
        // switch is not counted, the others are averaged
        if (trial % TUNE_REP > 0) cand_ms[trial / TUNE_REP] += ms / (TUNE_REP - 1);
        if (++trial >= TUNE_REP * static_cast<int>(cand.size())) {
            size_t best = 0;
            for (size_t i = 1; i < cand.size(); i++)
                if (cand_ms[i] < cand_ms[best]) best = i;
            auto has_cand = [&](int t) {
                for (int x : cand) if (x == t) return true;
                return false;
            };
            int next_tpa = 0;
            if (cand.size() > 1) {
                if (climb_dir == 0) {
                    float second_ms = 1.0e30f;
                    for (size_t i = 0; i < cand.size(); i++)
                        if (i != best && cand_ms[i] < second_ms) second_ms = cand_ms[i];
                    if (cand_ms[best] < 0.98f * second_ms) {
                        if (cand[best] * 2 <= KANGD3_MAX_TPA && !has_cand(cand[best] * 2)) {
                            climb_dir = 1;
                            next_tpa = cand[best] * 2;
                        } else if (cand[best] / 2 >= 1 && !has_cand(cand[best] / 2)) {
                            climb_dir = -1;
                            next_tpa = cand[best] / 2;
                        }
                    }
                } else {
                    float prev_best = cand_ms[0];
                    for (size_t i = 1; i + 1 < cand.size(); i++)
                        if (cand_ms[i] < prev_best) prev_best = cand_ms[i];
                    if (cand_ms.back() < 0.98f * prev_best) {
                        const int step = (climb_dir > 0) ? (cand.back() * 2) : (cand.back() / 2);
                        if (step >= 1 && step <= KANGD3_MAX_TPA && !has_cand(step)) next_tpa = step;
                    }
                }
            }
            if (next_tpa > 0) {
                cand.push_back(next_tpa);
                cand_ms.push_back(0.0f);
                return;
            }
            tuned_tpa = cand[best];
            tune_log = "kernel auto, " + std::to_string(tune_n) + " atoms: ";
            for (size_t i = 0; i < cand.size(); i++)
                tune_log += std::to_string(cand[i]) + " thr/atom " + std::to_string(cand_ms[i]).substr(0, 6) + " ms" +
                            (i + 1 < cand.size() ? ", " : "");
            tune_log += " -> " + std::to_string(tuned_tpa);
            if (wtuning) {
                w_ms[wcur] = cand_ms[best];
                w_tpa[wcur] = tuned_tpa;
                advance_width();
            } else {
                start_prune_trial();
            }
        }
    }

    TypePars tp;
    int nt_user = 0;
    std::vector<int> type_map;
    bool type_map_uploaded = false;
    CellGrid grid;
    bool types_ready = false;

    DevBuf<int> cxyz, d_cxyz_u, cell_start, offk_cn, offk_vdw, mxc, d_type_map;
    DevBuf<int> d_cid_in, d_cid_out, d_idx_in, d_order, d_cell_count, d_err;
    DevBuf<unsigned char> d_cub_temp;
    DevBuf<double> d_frac_np, d_fminmax, d_ev_part, d_ev_out;
    HostBuf<double> h_np_buf, h_ev_ret;
    HostBuf<int> h_err_ret;
    HostBuf<unsigned long long> h_atm_cap;
    DevBuf<unsigned long long> atm_maxcnt;
    DevBuf<double> c6ref, cnref, f, ev;
    DevState<float> sf;
    DevState<double> sd;
    DevState<float> &state(float *) { return sf; }
    DevState<double> &state(double *) { return sd; }

    template <typename R>
    void compute_impl(int n, const double *x, const int *type0, const double *lat, const double *origin,
                      const int *periodic) {
        using clock = std::chrono::steady_clock;
        const ErrorFn &e = on_error;
        // every element is written by the passes (or by the download), so no zero fill is needed
        f_host.resize(3 * static_cast<size_t>(n), use_gpu, e);
        ev_host.resize(need_ev ? 7 * static_cast<size_t>(n) : 0, use_gpu, e);
        if (n == 0) return;
        DevState<R> &st = state(static_cast<R *>(nullptr));
        const int nt = tp.nt;
        auto t0 = clock::now();

        /* ---- host: cell list ---- */
        grid.reuse_offsets = true;
        if (!width_tunable()) { wcur = 0; wtuning = false; tune_adopt = false; }
        else if (tune_n > 0 && !tune_adopt && std::abs(n - tune_n) > tune_n / 10) reset_tuning();
        do {
            grid.build(n, x, type0, lat, origin, periodic, rthr, cnthr, current_width(), type_map.data(), nt_user);
        } while (width_duplicate());
        if (use_gpu) {
            st.pos_pin.resize(static_cast<size_t>(grid.n), true, e);
            for (int s = 0; s < grid.n; s++) {
                const size_t k = 3 * static_cast<size_t>(s);
                st.pos_pin[s] = Pos4<R>{static_cast<R>(grid.xrel[k]), static_cast<R>(grid.xrel[k + 1]),
                                        static_cast<R>(grid.xrel[k + 2]), grid.type[s]};
            }
            if (st.host.offsets_gen != grid.offsets_gen) {
                std::vector<R> d_cn(grid.offd_cn.begin(), grid.offd_cn.end());
                std::vector<R> d_vdw(grid.offd_vdw.begin(), grid.offd_vdw.end());
                st.host.offd_cn.swap(d_cn);
                st.host.offd_vdw.swap(d_vdw);
                st.host.offsets_gen = grid.offsets_gen;
            }
        } else {
            st.host.set_geometry(grid);
        }
        if (!st.host_types_ready) {
            st.host.set_types(tp, dmp);
            st.host_types_ready = true;
        }
        auto t1 = clock::now();

        const size_t nn = static_cast<size_t>(n);
        View<R> v;
        v.n = n;
        v.nt = nt;
        for (int d = 0; d < 3; d++) {
            v.nc[d] = grid.nc[d];
            v.periodic[d] = periodic[d];
        }
        v.damping = dmp.type;
        v.bz6 = (dmp.type == DAMP_ZEROM) ? static_cast<R>(dmp.beta / dmp.a1) : static_cast<R>(0);
        v.bz8 = (dmp.type == DAMP_ZEROM) ? static_cast<R>(dmp.beta / dmp.a2) : static_cast<R>(0);
        for (int c = 0; c < 3; c++) {
            v.blo[c] = static_cast<R>(grid.xrel_lo[c]);
            v.bhi[c] = static_cast<R>(grid.xrel_hi[c]);
        }
        v.rthr = static_cast<R>(rthr);
        v.cnthr = static_cast<R>(cnthr);
        v.s6 = static_cast<R>(dmp.s6);
        v.atm = atm;
        v.rthr3 = static_cast<R>(rthr3);
        v.s9 = static_cast<R>(1.0);
        if (atm && !(rthr3 > 0.0 && rthr3 <= cnthr)) on_error("ATM cutoff must be positive and not larger than the CN cutoff");
        v.noff_cn = static_cast<int>(grid.offk_cn.size() / 3);
        v.noff_vdw = static_cast<int>(grid.offk_vdw.size() / 3);

        tpa_used = use_gpu ? choose_tpa(n, v.noff_vdw) : 1;
        const bool autok = use_gpu && kernel_mode == 2 && tpa_fixed == 0;
        const bool measuring = autok && (tuned_tpa == 0 || pt_left > 0 || mb_left > 0);
        // compile-time variant of pass 3 (the fast pair term exists for BJ damping only; keep r^14 below fp32 overflow)
        const bool allow_fast = fast_math && dmp.type == DAMP_BJ && (std::is_same<R, double>::value || rthr <= 2.5e5);
        const int vdw_opt = (allow_fast ? VDW_OPT_FAST : 0) | (prune_now() ? VDW_OPT_PRUNE : 0) |
                            (need_ev ? 0 : VDW_OPT_NOEV);
        v.prune_cn = (vdw_opt & VDW_OPT_PRUNE) ? 1 : 0;    // the CN passes skip out-of-range cells too (same results)

        if (!use_gpu) {
            /* ---- host path: same per-atom functions, one loop per pass ---- */
            st.h_cn.assign(nn, 0); st.h_p.assign(nn * MAXC, 0); st.h_dp.assign(nn * MAXC, 0);
            st.h_G.assign(nn * nt * MAXC, 0); st.h_dc6i.assign(nn, 0);
            v.pos = st.host.pos.data(); v.cxyz = grid.cxyz.data();
            v.cell_start = grid.cell_start.data();
            v.offk_cn = grid.offk_cn.data(); v.offd_cn = st.host.offd_cn.data();
            v.offk_vdw = grid.offk_vdw.data(); v.offd_vdw = st.host.offd_vdw.data();
            v.rcov = st.host.rcov.data(); v.pairpar = st.host.pairpar.data(); v.r0ab = st.host.r0ab.data(); v.r0c = st.host.r0c.data();
            v.c6ref = tp.c6ref.data(); v.cnref = tp.cnref.data(); v.mxc = tp.mxc.data();
            v.cn = st.h_cn.data(); v.p = st.h_p.data(); v.dp = st.h_dp.data(); v.G = st.h_G.data();
            v.dc6i = st.h_dc6i.data(); v.f = f_host.data(); v.ev = need_ev ? ev_host.data() : nullptr;
            auto t2 = clock::now();
            #pragma omp parallel for schedule(dynamic, 8)
            for (int i = 0; i < n; i++) atom_cn(v, i);
            auto t3 = clock::now();
            #pragma omp parallel for
            for (int i = 0; i < n; i++) atom_weights(v, i);
            auto t4 = clock::now();
            #pragma omp parallel for schedule(dynamic, 8)
            for (int i = 0; i < n; i++) {
                switch (vdw_opt) {
                    case 1: atom_vdw<1>(v, i); break;
                    case 2: atom_vdw<2>(v, i); break;
                    case 3: atom_vdw<3>(v, i); break;
                    case 4: atom_vdw<4>(v, i); break;
                    case 5: atom_vdw<5>(v, i); break;
                    case 6: atom_vdw<6>(v, i); break;
                    case 7: atom_vdw<7>(v, i); break;
                    default: atom_vdw<0>(v, i);
                }
            }
            auto t5 = clock::now();
            t_atm_call = 0.0;
            if (atm) {
                std::atomic<bool> failed{false};
                std::exception_ptr omp_ex = nullptr;
                #pragma omp parallel for schedule(dynamic, 1)
                for (int i = 0; i < n; i++) {
                    if (failed.load(std::memory_order_relaxed)) continue;
                    try {
                        if (need_ev) atom_atm<0>(v, i);
                        else atom_atm<1>(v, i);
                    } catch (...) {
                        #pragma omp critical
                        {
                            if (!omp_ex) omp_ex = std::current_exception();
                        }
                        failed.store(true, std::memory_order_relaxed);
                    }
                }
                if (omp_ex) std::rethrow_exception(omp_ex);
                t_atm_call = std::chrono::duration<double>(clock::now() - t5).count();
            }
            #pragma omp parallel for schedule(dynamic, 8)
            for (int i = 0; i < n; i++) {
                if (need_ev) atom_cnforce<0>(v, i);
                else atom_cnforce<1>(v, i);
            }
            auto t6 = clock::now();
            record(t0, t1, t2, t3, t4, t5, t6, t6, v, false);
            return;
        }

        /* ---- upload ---- */
        if (!st.types_uploaded) {
            st.rcov.upload(st.host.rcov, e);
            st.pairpar.upload(st.host.pairpar, e);
            st.r0ab.upload(st.host.r0ab, e);
            st.r0c.upload(st.host.r0c, e);
            mxc.upload(tp.mxc, e);
            c6ref.upload(tp.c6ref, e);
            cnref.upload(tp.cnref, e);
            st.types_uploaded = true;
        }
        if (!type_map_uploaded) {
            d_type_map.upload(type_map, e);
            type_map_uploaded = true;
        }
        st.pos.upload(st.pos_pin.data(), st.pos_pin.size(), e);
        if (st.dev_offsets_gen != grid.offsets_gen) {     // fixed box: sent once
            st.offd_cn.upload(st.host.offd_cn, e);
            st.offd_vdw.upload(st.host.offd_vdw, e);
            st.dev_offsets_gen = grid.offsets_gen;
        }
        if (dev_offk_gen != grid.offsets_gen) {
            offk_cn.upload(grid.offk_cn, e);
            offk_vdw.upload(grid.offk_vdw, e);
            dev_offk_gen = grid.offsets_gen;
        }
        cxyz.upload(grid.cxyz, e);
        cell_start.upload(grid.cell_start, e);
        st.cn.reserve(nn, e);
        st.p.reserve(nn * MAXC, e);
        st.dp.reserve(nn * MAXC, e);
        st.G.reserve(nn * nt * MAXC, e);
        st.dc6i.reserve(nn, e);
        f.reserve(3 * nn, e);
        if (need_ev) ev.reserve(7 * nn, e);

        v.pos = st.pos.p; v.cxyz = cxyz.p; v.cell_start = cell_start.p;
        v.offk_cn = offk_cn.p; v.offd_cn = st.offd_cn.p; v.offk_vdw = offk_vdw.p; v.offd_vdw = st.offd_vdw.p;
        v.rcov = st.rcov.p; v.pairpar = st.pairpar.p; v.r0ab = st.r0ab.p; v.r0c = st.r0c.p;
        v.c6ref = c6ref.p; v.cnref = cnref.p; v.mxc = mxc.p;
        v.cn = st.cn.p; v.p = st.p.p; v.dp = st.dp.p; v.G = st.G.p; v.dc6i = st.dc6i.p;
        v.f = f.p; v.ev = need_ev ? ev.p : nullptr;
        if (timing) cuda_check(cudaDeviceSynchronize(), "upload", e);
        auto t2 = clock::now();

        /* ---- GPU passes ---- */
        const bool record_gpu_ms = autok && (measuring || retune);
        if (record_gpu_ms) {
            mon_pending = false;
            if (!ev0) {
                cudaEvent_t tmp = nullptr;
                cuda_check(cudaEventCreate(&tmp), "cudaEventCreate", e);
                ev0 = tmp;
            }
            if (!ev1) {
                cudaEvent_t tmp = nullptr;
                cuda_check(cudaEventCreate(&tmp), "cudaEventCreate", e);
                ev1 = tmp;
            }
            cuda_check(cudaEventRecord(ev0), "cudaEventRecord", e);
        }
        const int threads = 128;
        const int blocks = (n + threads - 1) / threads;
        const bool big = tpa_used > KANGD3_BLOCK;
        const int gb = big ? KANGD3_BLOCK_BIG : KANGD3_BLOCK;
        const int gblocks = (n + gb / tpa_used - 1) / (gb / tpa_used);

#define KANGD3_LAUNCH_CN_S(W, STRM)                                                                       \
    if (big) kangd3_kernel_cn_group<R, KANGD3_BLOCK_BIG, W><<<gblocks, KANGD3_BLOCK_BIG, 0, STRM>>>(v, tpa_used); \
    else if (tpa_used > 32) kangd3_kernel_cn_group<R, KANGD3_BLOCK, W><<<gblocks, KANGD3_BLOCK, 0, STRM>>>(v, tpa_used); \
    else if (tpa_used > 1) kangd3_kernel_cn_warp<R, KANGD3_BLOCK, W><<<gblocks, KANGD3_BLOCK, 0, STRM>>>(v, tpa_used); \
    else kangd3_kernel_cn<R, W><<<blocks, threads, 0, STRM>>>(v)
        KANGD3_LAUNCH_CN_S(1, 0);
        cuda_check(cudaGetLastError(), "launch of kangd3_kernel_cn", e);
        if (timing) cuda_check(cudaDeviceSynchronize(), "kangd3_kernel_cn", e);
        auto t3 = clock::now();

        auto t4 = clock::now();

#define KANGD3_LAUNCH_VDW_S(O, STRM)                                                                      \
    if (big) kangd3_kernel_vdw_group<R, KANGD3_BLOCK_BIG, O><<<gblocks, KANGD3_BLOCK_BIG, 0, STRM>>>(v, tpa_used); \
    else if (tpa_used > 32) kangd3_kernel_vdw_group<R, KANGD3_BLOCK, O><<<gblocks, KANGD3_BLOCK, 0, STRM>>>(v, tpa_used); \
    else if (tpa_used > 1) {                                                                              \
        if constexpr (std::is_same<R, float>::value) {                                                    \
            if (vdw_cap_now()) kangd3_kernel_vdw_warp<R, KANGD3_BLOCK, O, 1><<<gblocks, KANGD3_BLOCK, 0, STRM>>>(v, tpa_used); \
            else kangd3_kernel_vdw_warp<R, KANGD3_BLOCK, O, 0><<<gblocks, KANGD3_BLOCK, 0, STRM>>>(v, tpa_used); \
        } else {                                                                                          \
            kangd3_kernel_vdw_warp<R, KANGD3_BLOCK, O, 0><<<gblocks, KANGD3_BLOCK, 0, STRM>>>(v, tpa_used); \
        }                                                                                                 \
    } else {                                                                                              \
        if constexpr (std::is_same<R, float>::value) {                                                    \
            if (vdw_cap_now()) kangd3_kernel_vdw<R, O, 1><<<blocks, threads, 0, STRM>>>(v);               \
            else kangd3_kernel_vdw<R, O, 0><<<blocks, threads, 0, STRM>>>(v);                             \
        } else {                                                                                          \
            kangd3_kernel_vdw<R, O, 0><<<blocks, threads, 0, STRM>>>(v);                                  \
        }                                                                                                 \
    }
        switch (vdw_opt) {
            case 1: KANGD3_LAUNCH_VDW_S(1, 0); break;
            case 2: KANGD3_LAUNCH_VDW_S(2, 0); break;
            case 3: KANGD3_LAUNCH_VDW_S(3, 0); break;
            case 4: KANGD3_LAUNCH_VDW_S(4, 0); break;
            case 5: KANGD3_LAUNCH_VDW_S(5, 0); break;
            case 6: KANGD3_LAUNCH_VDW_S(6, 0); break;
            case 7: KANGD3_LAUNCH_VDW_S(7, 0); break;
            default: KANGD3_LAUNCH_VDW_S(0, 0);
        }
        cuda_check(cudaGetLastError(), "launch of kangd3_kernel_vdw", e);
        if (timing) cuda_check(cudaDeviceSynchronize(), "kangd3_kernel_vdw", e);
        auto t5 = clock::now();

        t_atm_call = 0.0;
        if (atm) {
            // largest neighbor list inside the ATM cutoff sets the size of the per-block lists
            atm_maxcnt.reserve(1, e);
            cuda_check(cudaMemset(atm_maxcnt.p, 0, sizeof(unsigned long long)), "cudaMemset", e);
            kangd3_kernel_atm_count<R><<<blocks, threads>>>(v, atm_maxcnt.p);
            cuda_check(cudaGetLastError(), "launch of kangd3_kernel_atm_count", e);
            unsigned long long cap64 = 0;
            atm_maxcnt.download(&cap64, 1, e);
            const size_t max_bytes = static_cast<size_t>(2) << 30;
            const unsigned long long max_cap = std::min<unsigned long long>(
                static_cast<unsigned long long>(INT_MAX),
                static_cast<unsigned long long>(max_bytes / sizeof(AtmNb<R>)));
            if (cap64 > max_cap) e("ATM single-block neighbor list exceeds 2 GiB cap");
            const int cap = std::max<int>(static_cast<int>(cap64), 1);
            atm_cap_last = cap;
            size_t nblk = std::min<size_t>(nn, 8 * static_cast<size_t>(gpu_sms));
            const size_t per = static_cast<size_t>(cap) * sizeof(AtmNb<R>);
            while (nblk > 1 && nblk * per > max_bytes) nblk /= 2;     // at most 2 GiB of lists
            const size_t need = nblk * static_cast<size_t>(cap);
            if (need > st.atm_list.cap) {
                // allocate with 12.5 % headroom (capped at 2 GiB) so +1 neighbor growth in MD does not reallocate
                const size_t max_el = max_bytes / sizeof(AtmNb<R>);
                const size_t want = std::min(max_el, need + need / 8 + nblk * 16);
                st.atm_list.reserve_exact(std::max(need, want), e);
            }
            if (need_ev) kangd3_kernel_atm<R, 0><<<static_cast<int>(nblk), KANGD3_ATM_B>>>(v, st.atm_list.p, cap);
            else kangd3_kernel_atm<R, 1><<<static_cast<int>(nblk), KANGD3_ATM_B>>>(v, st.atm_list.p, cap);
            cuda_check(cudaGetLastError(), "launch of kangd3_kernel_atm", e);
            if (timing) {
                cuda_check(cudaDeviceSynchronize(), "kangd3_kernel_atm", e);
                t_atm_call = std::chrono::duration<double>(clock::now() - t5).count();
            }
        }
#define KANGD3_LAUNCH_CNF_S(NOEV, STRM)                                                                   \
    if (big) kangd3_kernel_cnforce_group<R, KANGD3_BLOCK_BIG, NOEV><<<gblocks, KANGD3_BLOCK_BIG, 0, STRM>>>(v, tpa_used); \
    else if (tpa_used > 32) kangd3_kernel_cnforce_group<R, KANGD3_BLOCK, NOEV><<<gblocks, KANGD3_BLOCK, 0, STRM>>>(v, tpa_used); \
    else if (tpa_used > 1) kangd3_kernel_cnforce_warp<R, KANGD3_BLOCK, NOEV><<<gblocks, KANGD3_BLOCK, 0, STRM>>>(v, tpa_used); \
    else kangd3_kernel_cnforce<R, NOEV><<<blocks, threads, 0, STRM>>>(v)
        if (need_ev) { KANGD3_LAUNCH_CNF_S(0, 0); } else { KANGD3_LAUNCH_CNF_S(1, 0); }
        cuda_check(cudaGetLastError(), "launch of kangd3_kernel_cnforce", e);
        if (record_gpu_ms) cuda_check(cudaEventRecord(ev1), "cudaEventRecord", e);
        if (timing) cuda_check(cudaDeviceSynchronize(), "kangd3_kernel_cnforce", e);
        auto t6 = clock::now();

        /* ---- download ---- */
        f.download(f_host.data(), 3 * nn, e);
        if (need_ev) ev.download(ev_host.data(), 7 * nn, e);
        auto t7 = clock::now();
        if (record_gpu_ms) {
            float ms = 0.0f;
            cuda_check(cudaEventElapsedTime(&ms, ev0, ev1), "cudaEventElapsedTime", e);
            const int cur_ev = need_ev ? 1 : 0;
            if (measuring) record_trial(ms, cur_ev); else monitor(ms, cur_ev);
        }
        if (dev_mem_used_mib < 0) {
            size_t fr = 0, tot = 0;
            if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) dev_mem_used_mib = static_cast<long>((tot - fr) >> 20);
        }
        record(t0, t1, t2, t3, t4, t5, t6, t7, v, measuring);
    }

    template <typename R>
    void compute_device_impl(int n, const DeviceIO &io, const double *lat_ang, const double *origin_ang,
                             const int *periodic_in) {
        using clock = std::chrono::steady_clock;
        const ErrorFn &e = on_error;
        cudaStream_t stream = io.stream;
        DevState<R> &st = state(static_cast<R *>(nullptr));
        const int nt = tp.nt;
        const size_t nn = static_cast<size_t>(n);
        const bool all_periodic = periodic_in[0] && periodic_in[1] && periodic_in[2];
        const int threads = 128;
        const int blocks = (n + threads - 1) / threads;
        auto t0 = clock::now();

        // Static parameter tables (uploaded once per precision / element table change)
        if (!st.host_types_ready) {
            st.host.set_types(tp, dmp);
            st.host_types_ready = true;
        }
        if (!st.types_uploaded) {
            st.rcov.upload_async(st.host.rcov.data(), st.host.rcov.size(), stream, e);
            st.pairpar.upload_async(st.host.pairpar.data(), st.host.pairpar.size(), stream, e);
            st.r0ab.upload_async(st.host.r0ab.data(), st.host.r0ab.size(), stream, e);
            st.r0c.upload_async(st.host.r0c.data(), st.host.r0c.size(), stream, e);
            mxc.upload_async(tp.mxc.data(), tp.mxc.size(), stream, e);
            c6ref.upload_async(tp.c6ref.data(), tp.c6ref.size(), stream, e);
            cnref.upload_async(tp.cnref.data(), tp.cnref.size(), stream, e);
            st.types_uploaded = true;
        }
        if (!type_map_uploaded) {
            d_type_map.upload_async(type_map.data(), type_map.size(), stream, e);
            type_map_uploaded = true;
        }

        // Validate lattice & origin on host (9 + 3 doubles)
        double lat_in_bohr[9], orig_in_bohr[3];
        for (int d = 0; d < 3; d++) {
            if (!std::isfinite(origin_ang[d])) e("non-finite box origin");
            orig_in_bohr[d] = origin_ang[d] / AU_TO_ANG;
        }
        for (int k = 0; k < 9; k++) {
            if (!std::isfinite(lat_ang[k])) e("non-finite lattice vector");
            lat_in_bohr[k] = lat_ang[k] / AU_TO_ANG;
        }
        double inv_in[9], h_in[3];
        compute_lattice_metric(lat_in_bohr, inv_in, h_in);

        d_err.reserve(1, e);
        cuda_check(cudaMemsetAsync(d_err.p, 0, sizeof(int), stream), "cudaMemsetAsync d_err", e);

        // Non-periodic fractional min/max (executed on GPU ONLY when at least one axis is non-periodic)
        double fmin_np[3] = {0.0, 0.0, 0.0}, fmax_np[3] = {1.0, 1.0, 1.0};
        if (!all_periodic) {
            d_frac_np.reserve(3 * nn, e);
            d_fminmax.reserve(6, e);
            h_np_buf.resize(6, true, e);
            h_err_ret.resize(1, true, e);
            BoxParams bp_np{};
            for (int d = 0; d < 3; d++) {
                bp_np.orig_ang[d] = origin_ang[d];
                bp_np.periodic[d] = periodic_in[d];
                bp_np.nc[d] = 1;
            }
            for (int k = 0; k < 9; k++) { bp_np.inv[k] = inv_in[k]; bp_np.cellvec[k] = 0.0; }
            if (io.pos_fp32)
                kangd3_kernel_nonperiodic_frac<true><<<blocks, threads, 0, stream>>>(
                    n, io.d_pos, io.pos_stride_atom, io.pos_stride_comp, bp_np, d_frac_np.p, d_err.p);
            else
                kangd3_kernel_nonperiodic_frac<false><<<blocks, threads, 0, stream>>>(
                    n, io.d_pos, io.pos_stride_atom, io.pos_stride_comp, bp_np, d_frac_np.p, d_err.p);
            cuda_check(cudaGetLastError(), "launch of kangd3_kernel_nonperiodic_frac", e);
            size_t tmp_max = 16;
            for (int d = 0; d < 3; d++) {
                if (periodic_in[d]) continue;
                size_t tb1 = 0, tb2 = 0;
                double *col = d_frac_np.p + static_cast<size_t>(d) * nn;
                cuda_check(cub::DeviceReduce::Min(nullptr, tb1, col, d_fminmax.p + d, n, stream), "CUB Min size", e);
                cuda_check(cub::DeviceReduce::Max(nullptr, tb2, col, d_fminmax.p + 3 + d, n, stream), "CUB Max size", e);
                tmp_max = std::max(tmp_max, std::max(tb1, tb2));
            }
            d_cub_temp.reserve(tmp_max, e);
            for (int d = 0; d < 3; d++) {
                if (periodic_in[d]) continue;
                size_t tb = d_cub_temp.cap;
                double *col = d_frac_np.p + static_cast<size_t>(d) * nn;
                cuda_check(cub::DeviceReduce::Min(d_cub_temp.p, tb, col, d_fminmax.p + d, n, stream), "CUB Min", e);
                tb = d_cub_temp.cap;
                cuda_check(cub::DeviceReduce::Max(d_cub_temp.p, tb, col, d_fminmax.p + 3 + d, n, stream), "CUB Max", e);
            }
            d_fminmax.download_async(h_np_buf.p, 6, stream, e);
            d_err.download_async(h_err_ret.p, 1, stream, e);
            cuda_check(cudaStreamSynchronize(stream), "non-periodic bounds sync", e);
            if (h_err_ret[0] != 0) e("non-finite atom position");
            for (int d = 0; d < 3; d++) {
                if (periodic_in[d]) continue;
                fmin_np[d] = h_np_buf[d];
                fmax_np[d] = h_np_buf[3 + d];
            }
        }

        // Choose cell width (matching compute_impl width autotuning) & build offsets cache on host
        grid.reuse_offsets = true;
        if (!width_tunable()) { wcur = 0; wtuning = false; tune_adopt = false; }
        else if (tune_n > 0 && !tune_adopt && std::abs(n - tune_n) > tune_n / 10) reset_tuning();

        double lat_eff[9], orig_eff[3], inv_eff[9], h_eff[3];
        int nc_eff[3] = {1, 1, 1};
        do {
            const double cw = current_width();
            if (!std::isfinite(cw) || !(cw > 0.0)) e("cell width must be finite and positive");
            int nc_np[3] = {0, 0, 0};
            if (!all_periodic) {
                quantize_nonperiodic_box(lat_in_bohr, orig_in_bohr, periodic_in, cw, fmin_np, fmax_np,
                                         grid.np_cache, lat_eff, orig_eff, nc_np);
                compute_lattice_metric(lat_eff, inv_eff, h_eff);
            } else {
                for (int k = 0; k < 9; k++) { lat_eff[k] = lat_in_bohr[k]; inv_eff[k] = inv_in[k]; }
                for (int d = 0; d < 3; d++) { orig_eff[d] = orig_in_bohr[d]; h_eff[d] = h_in[d]; }
            }
            for (int d = 0; d < 3; d++) {
                if (!periodic_in[d] && nc_np[d] > 0) {
                    nc_eff[d] = nc_np[d];
                } else {
                    const double q = std::floor(h_eff[d] / cw);
                    nc_eff[d] = (q >= 1.0) ? static_cast<int>(std::min(q, 1.0e9)) : 1;
                }
            }
            while (static_cast<double>(nc_eff[0]) * nc_eff[1] * nc_eff[2] > 16.0e6) {
                int dmax = 0;
                for (int d = 1; d < 3; d++) if (nc_eff[d] > nc_eff[dmax]) dmax = d;
                nc_eff[dmax] = (nc_eff[dmax] + 1) / 2;
            }
            grid.n = n;
            grid.update_offsets_from_metric(lat_eff, nc_eff, periodic_in, h_eff, rthr, cnthr);
        } while (width_duplicate());

        if (st.host.offsets_gen != grid.offsets_gen) {
            std::vector<R> d_cn(grid.offd_cn.begin(), grid.offd_cn.end());
            std::vector<R> d_vdw(grid.offd_vdw.begin(), grid.offd_vdw.end());
            st.host.offd_cn.swap(d_cn);
            st.host.offd_vdw.swap(d_vdw);
            st.host.offsets_gen = grid.offsets_gen;
        }
        if (st.dev_offsets_gen != grid.offsets_gen) {
            st.offd_cn.upload_async(st.host.offd_cn.data(), st.host.offd_cn.size(), stream, e);
            st.offd_vdw.upload_async(st.host.offd_vdw.data(), st.host.offd_vdw.size(), stream, e);
            st.dev_offsets_gen = grid.offsets_gen;
        }
        if (dev_offk_gen != grid.offsets_gen) {
            offk_cn.upload_async(grid.offk_cn.data(), grid.offk_cn.size(), stream, e);
            offk_vdw.upload_async(grid.offk_vdw.data(), grid.offk_vdw.size(), stream, e);
            dev_offk_gen = grid.offsets_gen;
        }

        // GPU cell binning & deterministic CUB radix sort
        const int ncells = nc_eff[0] * nc_eff[1] * nc_eff[2];
        BoxParams bp{};
        for (int d = 0; d < 3; d++) {
            bp.orig_ang[d] = orig_eff[d] * AU_TO_ANG;
            bp.nc[d] = nc_eff[d];
            bp.periodic[d] = periodic_in[d];
        }
        for (int k = 0; k < 9; k++) { bp.inv[k] = inv_eff[k]; bp.cellvec[k] = grid.cellvec[k]; }

        st.pos_u.reserve(nn, e);
        d_cxyz_u.reserve(3 * nn, e);
        d_cid_in.reserve(nn, e);
        d_idx_in.reserve(nn, e);
        d_cell_count.reserve(static_cast<size_t>(ncells) + 1, e);
        cell_start.reserve(static_cast<size_t>(ncells) + 1, e);
        cuda_check(cudaMemsetAsync(d_cell_count.p, 0, (static_cast<size_t>(ncells) + 1) * sizeof(int), stream),
                   "cudaMemsetAsync d_cell_count", e);
        if (io.pos_fp32)
            kangd3_kernel_bin_atoms<R, true><<<blocks, threads, 0, stream>>>(
                n, io.d_pos, io.pos_stride_atom, io.pos_stride_comp, io.d_types, io.type_offset,
                d_type_map.p, nt_user, bp, d_cid_in.p, d_idx_in.p, st.pos_u.p, d_cxyz_u.p, d_cell_count.p, d_err.p);
        else
            kangd3_kernel_bin_atoms<R, false><<<blocks, threads, 0, stream>>>(
                n, io.d_pos, io.pos_stride_atom, io.pos_stride_comp, io.d_types, io.type_offset,
                d_type_map.p, nt_user, bp, d_cid_in.p, d_idx_in.p, st.pos_u.p, d_cxyz_u.p, d_cell_count.p, d_err.p);
        cuda_check(cudaGetLastError(), "launch of kangd3_kernel_bin_atoms", e);

        const int *d_ord_ptr = nullptr;
        const Pos4<R> *d_pos_use = st.pos_u.p;
        const int *d_cxyz_use = d_cxyz_u.p;
        if (ncells == 1) {
            kangd3_kernel_set_cs1<<<1, 1, 0, stream>>>(n, cell_start.p);
            cuda_check(cudaGetLastError(), "launch of kangd3_kernel_set_cs1", e);
        } else {
            st.pos.reserve(nn, e);
            cxyz.reserve(3 * nn, e);
            d_cid_out.reserve(nn, e);
            d_order.reserve(nn, e);
            int end_bit = 0;
            unsigned int max_c = static_cast<unsigned int>(ncells - 1);
            while (max_c > 0) { end_bit++; max_c >>= 1; }
            if (end_bit == 0) end_bit = 1;
            size_t scan_bytes = 0, sort_bytes = 0;
            cuda_check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, d_cell_count.p, cell_start.p, ncells + 1, stream),
                       "CUB Scan size", e);
            cuda_check(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_cid_in.p, d_cid_out.p,
                                                       d_idx_in.p, d_order.p, n, 0, end_bit, stream),
                       "CUB RadixSort size", e);
            d_cub_temp.reserve(std::max<size_t>(std::max(scan_bytes, sort_bytes), 16), e);
            size_t tb = d_cub_temp.cap;
            cuda_check(cub::DeviceScan::ExclusiveSum(d_cub_temp.p, tb, d_cell_count.p, cell_start.p, ncells + 1, stream),
                       "CUB Scan", e);
            tb = d_cub_temp.cap;
            cuda_check(cub::DeviceRadixSort::SortPairs(d_cub_temp.p, tb, d_cid_in.p, d_cid_out.p,
                                                       d_idx_in.p, d_order.p, n, 0, end_bit, stream),
                       "CUB RadixSort", e);
            kangd3_kernel_gather_sorted<R><<<blocks, threads, 0, stream>>>(
                n, d_order.p, st.pos_u.p, d_cxyz_u.p, st.pos.p, cxyz.p);
            cuda_check(cudaGetLastError(), "launch of kangd3_kernel_gather_sorted", e);
            d_ord_ptr = d_order.p;
            d_pos_use = st.pos.p;
            d_cxyz_use = cxyz.p;
        }
        auto t1 = clock::now();
        auto t2 = t1;

        // Allocate workspace buffers
        st.cn.reserve(nn, e);
        st.p.reserve(nn * MAXC, e);
        st.dp.reserve(nn * MAXC, e);
        st.G.reserve(nn * nt * MAXC, e);
        st.dc6i.reserve(nn, e);
        f.reserve(3 * nn, e);
        if (need_ev) ev.reserve(7 * nn, e);

        // Analytic xrel bounds (SSOT, zero D2H sync for 3D periodic pruning)
        double blo_d[3], bhi_d[3];
        cell_xrel_bounds(grid.cellvec, blo_d, bhi_d);

        View<R> v;
        v.n = n;
        v.nt = nt;
        for (int d = 0; d < 3; d++) {
            v.nc[d] = nc_eff[d];
            v.periodic[d] = periodic_in[d];
            v.blo[d] = static_cast<R>(blo_d[d]);
            v.bhi[d] = static_cast<R>(bhi_d[d]);
        }
        v.damping = dmp.type;
        v.bz6 = (dmp.type == DAMP_ZEROM) ? static_cast<R>(dmp.beta / dmp.a1) : static_cast<R>(0);
        v.bz8 = (dmp.type == DAMP_ZEROM) ? static_cast<R>(dmp.beta / dmp.a2) : static_cast<R>(0);
        v.rthr = static_cast<R>(rthr);
        v.cnthr = static_cast<R>(cnthr);
        v.s6 = static_cast<R>(dmp.s6);
        v.atm = atm;
        v.rthr3 = static_cast<R>(rthr3);
        v.s9 = static_cast<R>(1.0);
        if (atm && !(rthr3 > 0.0 && rthr3 <= cnthr)) on_error("ATM cutoff must be positive and not larger than the CN cutoff");
        v.noff_cn = static_cast<int>(grid.offk_cn.size() / 3);
        v.noff_vdw = static_cast<int>(grid.offk_vdw.size() / 3);
        v.pos = d_pos_use; v.cxyz = d_cxyz_use; v.cell_start = cell_start.p;
        v.offk_cn = offk_cn.p; v.offd_cn = st.offd_cn.p; v.offk_vdw = offk_vdw.p; v.offd_vdw = st.offd_vdw.p;
        v.rcov = st.rcov.p; v.pairpar = st.pairpar.p; v.r0ab = st.r0ab.p; v.r0c = st.r0c.p;
        v.c6ref = c6ref.p; v.cnref = cnref.p; v.mxc = mxc.p;
        v.cn = st.cn.p; v.p = st.p.p; v.dp = st.dp.p; v.G = st.G.p; v.dc6i = st.dc6i.p;
        v.f = f.p; v.ev = need_ev ? ev.p : nullptr;

        tpa_used = choose_tpa(n, v.noff_vdw);
        const bool autok = kernel_mode == 2 && tpa_fixed == 0;
        const bool measuring = autok && (tuned_tpa == 0 || pt_left > 0 || mb_left > 0);
        const bool allow_fast = fast_math && dmp.type == DAMP_BJ && (std::is_same<R, double>::value || rthr <= 2.5e5);
        const int vdw_opt = (allow_fast ? VDW_OPT_FAST : 0) | (prune_now() ? VDW_OPT_PRUNE : 0) |
                            (need_ev ? 0 : VDW_OPT_NOEV);
        v.prune_cn = (vdw_opt & VDW_OPT_PRUNE) ? 1 : 0;

        // Non-blocking async monitor check before reusing ev0/ev1 in steady-state
        bool record_ev_now = false;
        if (autok && (measuring || retune)) {
            if (!ev0) {
                cudaEvent_t tmp = nullptr;
                cuda_check(cudaEventCreate(&tmp), "cudaEventCreate", e);
                ev0 = tmp;
            }
            if (!ev1) {
                cudaEvent_t tmp = nullptr;
                cuda_check(cudaEventCreate(&tmp), "cudaEventCreate", e);
                ev1 = tmp;
            }
            if (measuring) {
                mon_pending = false;
                record_ev_now = true;
            } else if (mon_pending) {
                const cudaError_t q = cudaEventQuery(ev1);
                if (q == cudaSuccess) {
                    float ms_prev = 0.0f;
                    cuda_check(cudaEventElapsedTime(&ms_prev, ev0, ev1), "cudaEventElapsedTime", e);
                    const int prev_ev = mon_pending_ev;
                    mon_pending = false;
                    monitor(ms_prev, prev_ev);
                } else if (q != cudaErrorNotReady) {
                    cuda_check(q, "cudaEventQuery", e);
                }
            }
            if (!measuring && retune && !mon_pending) record_ev_now = true;
        }
        if (record_ev_now) cuda_check(cudaEventRecord(ev0, stream), "cudaEventRecord", e);

        const bool big = tpa_used > KANGD3_BLOCK;
        const int gb = big ? KANGD3_BLOCK_BIG : KANGD3_BLOCK;
        const int gblocks = (n + gb / tpa_used - 1) / (gb / tpa_used);

        KANGD3_LAUNCH_CN_S(1, stream);
        cuda_check(cudaGetLastError(), "launch of kangd3_kernel_cn", e);
        if (timing) cuda_check(cudaStreamSynchronize(stream), "kangd3_kernel_cn", e);
        auto t3 = clock::now();
        auto t4 = t3;

        switch (vdw_opt) {
            case 1: KANGD3_LAUNCH_VDW_S(1, stream); break;
            case 2: KANGD3_LAUNCH_VDW_S(2, stream); break;
            case 3: KANGD3_LAUNCH_VDW_S(3, stream); break;
            case 4: KANGD3_LAUNCH_VDW_S(4, stream); break;
            case 5: KANGD3_LAUNCH_VDW_S(5, stream); break;
            case 6: KANGD3_LAUNCH_VDW_S(6, stream); break;
            case 7: KANGD3_LAUNCH_VDW_S(7, stream); break;
            default: KANGD3_LAUNCH_VDW_S(0, stream);
        }
        cuda_check(cudaGetLastError(), "launch of kangd3_kernel_vdw", e);
        if (timing) cuda_check(cudaStreamSynchronize(stream), "kangd3_kernel_vdw", e);
        auto t5 = clock::now();

        t_atm_call = 0.0;
        if (atm) {
            atm_maxcnt.reserve(1, e);
            h_atm_cap.resize(1, true, e);
            cuda_check(cudaMemsetAsync(atm_maxcnt.p, 0, sizeof(unsigned long long), stream), "cudaMemsetAsync atm_maxcnt", e);
            kangd3_kernel_atm_count<R><<<blocks, threads, 0, stream>>>(v, atm_maxcnt.p);
            cuda_check(cudaGetLastError(), "launch of kangd3_kernel_atm_count", e);
            atm_maxcnt.download_async(h_atm_cap.p, 1, stream, e);
            cuda_check(cudaStreamSynchronize(stream), "atm_maxcnt sync", e);
            const unsigned long long cap64 = h_atm_cap[0];
            const size_t max_bytes = static_cast<size_t>(2) << 30;
            const unsigned long long max_cap = std::min<unsigned long long>(
                static_cast<unsigned long long>(INT_MAX),
                static_cast<unsigned long long>(max_bytes / sizeof(AtmNb<R>)));
            if (cap64 > max_cap) e("ATM single-block neighbor list exceeds 2 GiB cap");
            const int cap = std::max<int>(static_cast<int>(cap64), 1);
            atm_cap_last = cap;
            size_t nblk = std::min<size_t>(nn, 8 * static_cast<size_t>(gpu_sms));
            const size_t per = static_cast<size_t>(cap) * sizeof(AtmNb<R>);
            while (nblk > 1 && nblk * per > max_bytes) nblk /= 2;
            const size_t need = nblk * static_cast<size_t>(cap);
            if (need > st.atm_list.cap) {
                const size_t max_el = max_bytes / sizeof(AtmNb<R>);
                const size_t want = std::min(max_el, need + need / 8 + nblk * 16);
                st.atm_list.reserve_exact(std::max(need, want), e);
            }
            if (need_ev) kangd3_kernel_atm<R, 0><<<static_cast<int>(nblk), KANGD3_ATM_B, 0, stream>>>(v, st.atm_list.p, cap);
            else kangd3_kernel_atm<R, 1><<<static_cast<int>(nblk), KANGD3_ATM_B, 0, stream>>>(v, st.atm_list.p, cap);
            cuda_check(cudaGetLastError(), "launch of kangd3_kernel_atm", e);
            if (timing) {
                cuda_check(cudaStreamSynchronize(stream), "kangd3_kernel_atm", e);
                t_atm_call = std::chrono::duration<double>(clock::now() - t5).count();
            }
        }

        if (need_ev) { KANGD3_LAUNCH_CNF_S(0, stream); } else { KANGD3_LAUNCH_CNF_S(1, stream); }
        cuda_check(cudaGetLastError(), "launch of kangd3_kernel_cnforce", e);
        if (record_ev_now) cuda_check(cudaEventRecord(ev1, stream), "cudaEventRecord", e);
        if (timing) cuda_check(cudaStreamSynchronize(stream), "kangd3_kernel_cnforce", e);
        auto t6 = clock::now();

#undef KANGD3_LAUNCH_CN_S
#undef KANGD3_LAUNCH_VDW_S
#undef KANGD3_LAUNCH_CNF_S

        // Scatter forces / per-atom energy / per-atom virial directly into caller device buffers
        double *d_e_dev = (!need_ev && io.ev_on_device) ? static_cast<double *>(io.out_energy) : nullptr;
        double *d_v_dev = (!need_ev && io.ev_on_device) ? static_cast<double *>(io.out_virial) : nullptr;
#define KANGD3_SCATTER(FP32, ACC, NEV) \
    kangd3_kernel_scatter_outputs<FP32, ACC, NEV><<<blocks, threads, 0, stream>>>( \
        n, d_ord_ptr, f.p, need_ev ? ev.p : nullptr, io.d_forces, io.force_stride_atom, io.force_stride_comp, \
        io.d_atom_energy, io.d_atom_virial, io.vatom_stride_atom, io.vatom_stride_comp, d_e_dev, d_v_dev, d_err.p)
        if (need_ev) {
            if (io.force_fp32) {
                if (io.accumulate) KANGD3_SCATTER(true, true, true);
                else KANGD3_SCATTER(true, false, true);
            } else {
                if (io.accumulate) KANGD3_SCATTER(false, true, true);
                else KANGD3_SCATTER(false, false, true);
            }
        } else {
            if (io.force_fp32) {
                if (io.accumulate) KANGD3_SCATTER(true, true, false);
                else KANGD3_SCATTER(true, false, false);
            } else {
                if (io.accumulate) KANGD3_SCATTER(false, true, false);
                else KANGD3_SCATTER(false, false, false);
            }
        }
#undef KANGD3_SCATTER
        cuda_check(cudaGetLastError(), "launch of kangd3_kernel_scatter_outputs", e);

        const bool want_global_ev = need_ev && (io.out_energy || io.out_virial);
        if (want_global_ev) {
            const int rblk = std::min(1024, (n + 255) / 256);
            d_ev_part.reserve(static_cast<size_t>(rblk) * 7, e);
            d_ev_out.reserve(8, e);
            double *e_ptr_dev = io.ev_on_device ? static_cast<double *>(io.out_energy) : nullptr;
            double *v_ptr_dev = io.ev_on_device ? static_cast<double *>(io.out_virial) : nullptr;
            kangd3_kernel_reduce_ev_p1<<<rblk, 256, 0, stream>>>(n, ev.p, d_ev_part.p);
            cuda_check(cudaGetLastError(), "launch of kangd3_kernel_reduce_ev_p1", e);
            kangd3_kernel_reduce_ev_p2<<<1, 256, 0, stream>>>(rblk, d_ev_part.p, d_err.p, d_ev_out.p,
                                                             e_ptr_dev, v_ptr_dev, io.accumulate);
            cuda_check(cudaGetLastError(), "launch of kangd3_kernel_reduce_ev_p2", e);
            if (!io.ev_on_device) {
                h_ev_ret.resize(8, true, e);
                d_ev_out.download_async(h_ev_ret.p, 8, stream, e);
                cuda_check(cudaStreamSynchronize(stream), "global ev download sync", e);
                if (h_ev_ret[7] == 1.0) e("non-finite atom position or out-of-range atom type");
                if (h_ev_ret[7] != 0.0) e("non-finite energy, force or virial (overlapping atoms?)");
                if (io.out_energy) {
                    if (io.accumulate) *static_cast<double *>(io.out_energy) += h_ev_ret[0];
                    else *static_cast<double *>(io.out_energy) = h_ev_ret[0];
                }
                if (io.out_virial) {
                    double *hv = static_cast<double *>(io.out_virial);
                    for (int c = 0; c < 6; c++) {
                        if (io.accumulate) hv[c] += h_ev_ret[1 + c];
                        else hv[c] = h_ev_ret[1 + c];
                    }
                }
            } else if (io.sync_check) {
                h_err_ret.resize(1, true, e);
                d_err.download_async(h_err_ret.p, 1, stream, e);
                cuda_check(cudaStreamSynchronize(stream), "device error check sync", e);
                if (h_err_ret[0] == 1) e("non-finite atom position or out-of-range atom type");
                if (h_err_ret[0] != 0) e("non-finite energy, force or virial (overlapping atoms?)");
            }
        } else {
            if (!need_ev && !io.ev_on_device && !io.accumulate) {
                if (io.out_energy) *static_cast<double *>(io.out_energy) = std::nan("");
                if (io.out_virial) {
                    double *hv = static_cast<double *>(io.out_virial);
                    for (int c = 0; c < 6; c++) hv[c] = std::nan("");
                }
            }
            if (io.sync_check) {
                h_err_ret.resize(1, true, e);
                d_err.download_async(h_err_ret.p, 1, stream, e);
                cuda_check(cudaStreamSynchronize(stream), "device error check sync", e);
                if (h_err_ret[0] == 1) e("non-finite atom position or out-of-range atom type");
                if (h_err_ret[0] != 0) e("non-finite energy, force or virial (overlapping atoms?)");
            }
        }
        auto t7 = clock::now();

        if (record_ev_now) {
            const int cur_ev = need_ev ? 1 : 0;
            if (measuring) {
                cuda_check(cudaEventSynchronize(ev1), "cudaEventSynchronize", e);
                float ms = 0.0f;
                cuda_check(cudaEventElapsedTime(&ms, ev0, ev1), "cudaEventElapsedTime", e);
                record_trial(ms, cur_ev);
            } else {
                mon_pending = true;
                mon_pending_ev = cur_ev;
            }
        }
        if (dev_mem_used_mib < 0) {
            size_t fr = 0, tot = 0;
            if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) dev_mem_used_mib = static_cast<long>((tot - fr) >> 20);
        }
        record(t0, t1, t2, t3, t4, t5, t6, t7, v, measuring);
    }

    template <typename TP, typename R>
    void record(TP t0, TP t1, TP t2, TP t3, TP t4, TP t5, TP t6, TP t7, const View<R> &v, bool tuning) {
        if (!timing) return;
        if (tuning) {
            ntune_calls++;
            t_tune += std::chrono::duration<double>(t7 - t0).count();
            return;
        }
        const TP tp_[8] = {t0, t1, t2, t3, t4, t5, t6, t7};
        for (int k = 0; k < 7; k++) t[k] += std::chrono::duration<double>(tp_[k + 1] - tp_[k]).count();
        t[5] -= t_atm_call;           // ATM is reported separately
        t_atm += t_atm_call;
        ncalls++;
        noff_cn_last = v.noff_cn;
        noff_vdw_last = v.noff_vdw;
        for (int d = 0; d < 3; d++) nc_last[d] = grid.nc[d];
    }
};

}    // namespace kangd3

#endif    // KANGD3_GPU_CUH
