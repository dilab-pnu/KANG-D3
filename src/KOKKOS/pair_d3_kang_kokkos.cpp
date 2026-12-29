/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   This file is distributed under the terms of the GNU General Public
   License version 2 (see LICENSE). Contributing author: Huiyeol Lee
   (Pusan National University), polar2251@pusan.ac.kr
   KANG-D3: Kernel-Accelerated, N-linear GPU DFT-D3, https://github.com/dilab-pnu/KANG-D3

   pair_style d3/kang/kk : zero-copy Kokkos wrapper around PairD3Kang.
   Native CUDA kernels and CUB stay isolated in pair_d3_kang.cu behind
   PairD3Kang::compute_device_bridge(...) so nvcc_wrapper never includes
   d3_kang_gpu.cuh or <cub/cub.cuh>.
------------------------------------------------------------------------- */

#include "pair_d3_kang_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "error.h"
#include "kokkos.h"
#include "memory_kokkos.h"

#include <climits>
#include <type_traits>

using namespace LAMMPS_NS;

namespace {

template<class DeviceType>
constexpr bool is_cuda_device_v() {
#ifdef KOKKOS_ENABLE_CUDA
    return std::is_same<DeviceType, Kokkos::Cuda>::value;
#else
    return false;
#endif
}

template<typename StrideT>
int checked_stride(StrideT s, Error *error, const char *name) {
    if (s <= 0 || static_cast<unsigned long long>(s) > static_cast<unsigned long long>(INT_MAX))
        error->one(FLERR, "pair d3/kang/kk: invalid device view stride for {}", name);
    return static_cast<int>(s);
}

}    // namespace

/* ---------------------------------------------------------------------- */

template<class DeviceType>
PairD3KangKokkos<DeviceType>::PairD3KangKokkos(LAMMPS *lmp) : PairD3Kang(lmp) {
    kokkosable = 1;
    atomKK = (AtomKokkos *) atom;
    execution_space = is_cuda_device_v<DeviceType>() ? ExecutionSpaceFromDevice<DeviceType>::space : Host;
    datamask_read = X_MASK | TYPE_MASK | F_MASK;
    datamask_modify = F_MASK | ENERGY_MASK | VIRIAL_MASK;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
PairD3KangKokkos<DeviceType>::~PairD3KangKokkos() {
    if (!copymode) {
        if (kk_eatom_alloc) {
            memoryKK->destroy_kokkos(k_eatom, eatom);
            eatom = nullptr;
            kk_eatom_alloc = false;
        }
        if (kk_vatom_alloc) {
            memoryKK->destroy_kokkos(k_vatom, vatom);
            vatom = nullptr;
            kk_vatom_alloc = false;
        }
    }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairD3KangKokkos<DeviceType>::settings(int narg, char **arg) {
    PairD3Kang::settings(narg, arg);
#ifdef LMP_KOKKOS_GPU
    if (use_gpu == 0 && is_cuda_device_v<DeviceType>())
        error->all(FLERR,
                   "pair d3/kang/kk: device cpu is not supported; use pair_style d3/kang ... device cpu "
                   "(or d3/kang/kk/host on CUDA Kokkos builds)");
#else
    if (use_gpu == 0)
        error->all(FLERR,
                   "pair d3/kang/kk: device cpu is not supported; use pair_style d3/kang ... device cpu");
#endif
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairD3KangKokkos<DeviceType>::init_style() {
    PairD3Kang::init_style();
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr (is_cuda_device_v<DeviceType>()) {
        // VerletKokkos::setup() clears auto_sync before pair->compute(); with 1 MPI rank,
        // no neighbor list, and all non-periodic boundaries (f/m/s), CommKokkos::borders()
        // never syncs host-initialized k_type/k_x to device. Sync once here with auto_sync=1
        // (matching CommKokkos::exchange/borders and AtomKokkos::sort).
        const int prev_auto_sync = lmp->kokkos->auto_sync;
        lmp->kokkos->auto_sync = 1;
        atomKK->sync(execution_space, X_MASK | TYPE_MASK);
        lmp->kokkos->auto_sync = prev_auto_sync;
    }
#endif
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairD3KangKokkos<DeviceType>::compute(int eflag, int vflag) {
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr (is_cuda_device_v<DeviceType>()) {
        ev_init(eflag, vflag, 0);

        if ((eflag_atom || vflag_atom) && !std::is_same<KK_ACC_FLOAT, double>::value)
            error->all(FLERR, "pair d3/kang/kk: per-atom energy/virial requires KOKKOS_PREC=double or mixed");

        if (eflag_atom) {
            if (!kk_eatom_alloc || static_cast<int>(k_eatom.template view<DeviceType>().extent(0)) < maxeatom) {
                if (kk_eatom_alloc) memoryKK->destroy_kokkos(k_eatom, eatom);
                memoryKK->create_kokkos(k_eatom, eatom, maxeatom, "pair:eatom");
                kk_eatom_alloc = true;
            }
            Kokkos::deep_copy(DeviceType(), k_eatom.template view<DeviceType>(), 0.0);
        }
        if (vflag_atom) {
            if (!kk_vatom_alloc || static_cast<int>(k_vatom.template view<DeviceType>().extent(0)) < maxvatom) {
                if (kk_vatom_alloc) memoryKK->destroy_kokkos(k_vatom, vatom);
                memoryKK->create_kokkos(k_vatom, vatom, maxvatom, "pair:vatom");
                kk_vatom_alloc = true;
            }
            Kokkos::deep_copy(DeviceType(), k_vatom.template view<DeviceType>(), 0.0);
        }

        const int n = atom->nlocal;
        if (n == 0) {
            if (eflag_atom) {
                k_eatom.template modify<DeviceType>();
                k_eatom.sync_host();
            }
            if (vflag_atom) {
                k_vatom.template modify<DeviceType>();
                k_vatom.sync_host();
            }
            return;
        }

        atomKK->sync(execution_space, datamask_read);

        auto d_x = atomKK->k_x.template view<DeviceType>();
        auto d_f = atomKK->k_f.template view<DeviceType>();
        auto d_type = atomKK->k_type.template view<DeviceType>();

        if (static_cast<int>(d_x.extent(0)) < n || static_cast<int>(d_f.extent(0)) < n ||
            static_cast<int>(d_type.extent(0)) < n)
            error->one(FLERR, "pair d3/kang/kk: Kokkos atom view shorter than nlocal");
        if (d_type.stride(0) != 1)
            error->one(FLERR, "pair d3/kang/kk: non-contiguous k_type view is not supported");

        const int x_sa = checked_stride(d_x.stride(0), error, "k_x atom");
        const int x_sc = checked_stride(d_x.stride(1), error, "k_x comp");
        const int f_sa = checked_stride(d_f.stride(0), error, "k_f atom");
        const int f_sc = checked_stride(d_f.stride(1), error, "k_f comp");

        double *eatom_ptr = nullptr;
        double *vatom_ptr = nullptr;
        int v_sa = 6;
        int v_sc = 1;
        if (eflag_atom || vflag_atom) {
            if constexpr (std::is_same<KK_ACC_FLOAT, double>::value) {
                if (eflag_atom) {
                    auto d_ea = k_eatom.template view<DeviceType>();
                    if (static_cast<int>(d_ea.extent(0)) < n || d_ea.stride(0) != 1)
                        error->one(FLERR, "pair d3/kang/kk: invalid k_eatom view layout");
                    eatom_ptr = d_ea.data();
                }
                if (vflag_atom) {
                    auto d_va = k_vatom.template view<DeviceType>();
                    if (static_cast<int>(d_va.extent(0)) < n)
                        error->one(FLERR, "pair d3/kang/kk: k_vatom view shorter than nlocal");
                    v_sa = checked_stride(d_va.stride(0), error, "k_vatom atom");
                    v_sc = checked_stride(d_va.stride(1), error, "k_vatom comp");
                    vatom_ptr = d_va.data();
                }
            } else {
                error->all(FLERR, "pair d3/kang/kk: per-atom energy/virial requires KOKKOS_PREC=double or mixed");
            }
        }

        const bool need_ev = (eflag_either || vflag_either) != 0;
        compute_device_bridge(
            n, d_x.data(), x_sa, x_sc, std::is_same<KK_FLOAT, float>::value,
            d_type.data(), d_f.data(), f_sa, f_sc, std::is_same<KK_ACC_FLOAT, float>::value,
            eatom_ptr, vatom_ptr, v_sa, v_sc,
            need_ev, eflag_global != 0, vflag_global != 0,
            static_cast<void *>(DeviceType().cuda_stream()));

        if (eflag || vflag) atomKK->modified(execution_space, datamask_modify);
        else atomKK->modified(execution_space, F_MASK);

        if (eflag_atom) {
            k_eatom.template modify<DeviceType>();
            k_eatom.sync_host();
        }
        if (vflag_atom) {
            k_vatom.template modify<DeviceType>();
            k_vatom.sync_host();
        }
        return;
    }
#endif

    // Host fallback (d3/kang/kk/host or non-CUDA Kokkos build)
    atomKK->sync(Host, X_MASK | TYPE_MASK | F_MASK);
    PairD3Kang::compute(eflag, vflag);
    if (eflag || vflag) atomKK->modified(Host, datamask_modify);
    else atomKK->modified(Host, F_MASK);
}

namespace LAMMPS_NS {
template class PairD3KangKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class PairD3KangKokkos<LMPHostType>;
#endif
}    // namespace LAMMPS_NS
