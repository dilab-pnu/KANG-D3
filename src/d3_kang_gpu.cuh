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
    void download(T *host, size_t n, const ErrorFn &e) {
        if (n) cuda_check(cudaMemcpy(host, p, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy to host", e);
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
    DevBuf<R> offd_cn, offd_vdw, rcov, pairpar, cn, p, dp, G, dc6i, r0ab, r0c;
    DevBuf<AtmNb<R>> atm_list;    // pass 3b: neighbor lists of the resident blocks
    std::vector<R> h_cn, h_p, h_dp, h_G, h_dc6i;      // host path work arrays
    bool host_types_ready = false;
    bool types_uploaded = false;
    long dev_offsets_gen = -1;    // generation of the offsets on the device (offd_cn, offd_vdw)

    void release() {
        dev_offsets_gen = -1;
        pos_pin.release();
        pos.release(); offd_cn.release(); offd_vdw.release(); rcov.release(); pairpar.release();
        cn.release(); p.release(); dp.release(); G.release(); dc6i.release(); r0ab.release(); r0c.release(); atm_list.release();
    }
};

}    // namespace kangd3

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

    void release() {
        int prev_dev = -1;
        const bool switch_dev = gpu_dev >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != gpu_dev;
        if (switch_dev) cudaSetDevice(gpu_dev);
        dev_offk_gen = -1;
        f_host.release(); ev_host.release();
        cxyz.release(); cell_start.release(); offk_cn.release(); offk_vdw.release(); mxc.release(); atm_maxcnt.release();
        d_type_map.release(); type_map_uploaded = false;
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

    DevBuf<int> cxyz, cell_start, offk_cn, offk_vdw, mxc, d_type_map;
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

#define KANGD3_LAUNCH_CN(W)                                                                              \
    if (big) kangd3_kernel_cn_group<R, KANGD3_BLOCK_BIG, W><<<gblocks, KANGD3_BLOCK_BIG>>>(v, tpa_used);      \
    else if (tpa_used > 32) kangd3_kernel_cn_group<R, KANGD3_BLOCK, W><<<gblocks, KANGD3_BLOCK>>>(v, tpa_used);     \
    else if (tpa_used > 1) kangd3_kernel_cn_warp<R, KANGD3_BLOCK, W><<<gblocks, KANGD3_BLOCK>>>(v, tpa_used);   \
    else kangd3_kernel_cn<R, W><<<blocks, threads>>>(v)
        KANGD3_LAUNCH_CN(1);
#undef KANGD3_LAUNCH_CN
        cuda_check(cudaGetLastError(), "launch of kangd3_kernel_cn", e);
        if (timing) cuda_check(cudaDeviceSynchronize(), "kangd3_kernel_cn", e);
        auto t3 = clock::now();

        auto t4 = clock::now();

#define KANGD3_LAUNCH_VDW(O)                                                                              \
    if (big) kangd3_kernel_vdw_group<R, KANGD3_BLOCK_BIG, O><<<gblocks, KANGD3_BLOCK_BIG>>>(v, tpa_used);     \
    else if (tpa_used > 32) kangd3_kernel_vdw_group<R, KANGD3_BLOCK, O><<<gblocks, KANGD3_BLOCK>>>(v, tpa_used);     \
    else if (tpa_used > 1) {                                                                              \
        if constexpr (std::is_same<R, float>::value) {                                                    \
            if (vdw_cap_now()) kangd3_kernel_vdw_warp<R, KANGD3_BLOCK, O, 1><<<gblocks, KANGD3_BLOCK>>>(v, tpa_used); \
            else kangd3_kernel_vdw_warp<R, KANGD3_BLOCK, O, 0><<<gblocks, KANGD3_BLOCK>>>(v, tpa_used);   \
        } else {                                                                                          \
            kangd3_kernel_vdw_warp<R, KANGD3_BLOCK, O, 0><<<gblocks, KANGD3_BLOCK>>>(v, tpa_used);        \
        }                                                                                                 \
    } else {                                                                                              \
        if constexpr (std::is_same<R, float>::value) {                                                    \
            if (vdw_cap_now()) kangd3_kernel_vdw<R, O, 1><<<blocks, threads>>>(v);                        \
            else kangd3_kernel_vdw<R, O, 0><<<blocks, threads>>>(v);                                      \
        } else {                                                                                          \
            kangd3_kernel_vdw<R, O, 0><<<blocks, threads>>>(v);                                           \
        }                                                                                                 \
    }
        switch (vdw_opt) {
            case 1: KANGD3_LAUNCH_VDW(1); break;
            case 2: KANGD3_LAUNCH_VDW(2); break;
            case 3: KANGD3_LAUNCH_VDW(3); break;
            case 4: KANGD3_LAUNCH_VDW(4); break;
            case 5: KANGD3_LAUNCH_VDW(5); break;
            case 6: KANGD3_LAUNCH_VDW(6); break;
            case 7: KANGD3_LAUNCH_VDW(7); break;
            default: KANGD3_LAUNCH_VDW(0);
        }
#undef KANGD3_LAUNCH_VDW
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
#define KANGD3_LAUNCH_CNF(NOEV)                                                                                   \
    if (big) kangd3_kernel_cnforce_group<R, KANGD3_BLOCK_BIG, NOEV><<<gblocks, KANGD3_BLOCK_BIG>>>(v, tpa_used);  \
    else if (tpa_used > 32) kangd3_kernel_cnforce_group<R, KANGD3_BLOCK, NOEV><<<gblocks, KANGD3_BLOCK>>>(v, tpa_used); \
    else if (tpa_used > 1) kangd3_kernel_cnforce_warp<R, KANGD3_BLOCK, NOEV><<<gblocks, KANGD3_BLOCK>>>(v, tpa_used);   \
    else kangd3_kernel_cnforce<R, NOEV><<<blocks, threads>>>(v)
        if (need_ev) { KANGD3_LAUNCH_CNF(0); } else { KANGD3_LAUNCH_CNF(1); }
#undef KANGD3_LAUNCH_CNF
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
