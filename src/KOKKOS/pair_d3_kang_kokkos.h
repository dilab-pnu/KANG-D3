/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   This file is distributed under the terms of the GNU General Public
   License version 2 (see LICENSE). Contributing author: Huiyeol Lee
   (Pusan National University), polar2251@pusan.ac.kr
   KANG-D3: Kernel-Accelerated, N-linear GPU DFT-D3, https://github.com/dilab-pnu/KANG-D3

   Zero-copy Kokkos wrapper for pair_style d3/kang. Device execution reads
   Kokkos device views directly and accumulates into d_f without host sync.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(d3/kang/kk,PairD3KangKokkos<LMPDeviceType>);
PairStyle(d3/kang/kk/device,PairD3KangKokkos<LMPDeviceType>);
PairStyle(d3/kang/kk/host,PairD3KangKokkos<LMPHostType>);
// clang-format on
#else

#ifndef LMP_PAIR_D3_KANG_KOKKOS_H
#define LMP_PAIR_D3_KANG_KOKKOS_H

#include "pair_d3_kang.h"
#include "pair_kokkos.h"

namespace LAMMPS_NS {

template<class DeviceType>
class PairD3KangKokkos : public PairD3Kang {
  public:
    typedef DeviceType device_type;

    PairD3KangKokkos(class LAMMPS *);
    ~PairD3KangKokkos() override;

    void compute(int, int) override;
    void settings(int, char **) override;
    void init_style() override;

  protected:
    DAT::ttransform_kkacc_1d k_eatom;
    DAT::ttransform_kkacc_1d_6 k_vatom;
    bool kk_eatom_alloc = false;
    bool kk_vatom_alloc = false;
};

}    // namespace LAMMPS_NS

#endif
#endif
