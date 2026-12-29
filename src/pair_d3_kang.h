/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   This file is distributed under the terms of the GNU General Public
   License version 2 (see LICENSE). Contributing author: Huiyeol Lee
   (Pusan National University), polar2251@pusan.ac.kr
   KANG-D3: Kernel-Accelerated, N-linear GPU DFT-D3, https://github.com/dilab-pnu/KANG-D3

   pair_style d3/kang damping functional [cutoff R] [cn_cutoff R] [precision fp32|fp64]
                      [device gpu|cpu] [kernel auto|block|thread] [threads_per_atom N] [cell W]
                      [prune auto|yes|no] [retune yes|no] [math strict|fast] [three_body yes|no]
                      [rcut3 R] [timing yes|no]
   pair_coeff * * element1 element2 ...

   Cutoffs in Angstrom, defaults as in VASP (50.2, 20.0).
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(d3/kang, PairD3Kang);
// clang-format on
#else

#ifndef LMP_PAIR_D3_KANG_H
#define LMP_PAIR_D3_KANG_H

#include "pair.h"

#include <string>
#include <vector>

namespace LAMMPS_NS {

class PairD3Kang : public Pair {
  public:
    PairD3Kang(class LAMMPS *);
    ~PairD3Kang() override;

    void compute(int, int) override;
    void settings(int, char **) override;
    void coeff(int, char **) override;
    double init_one(int, int) override;
    void init_style() override;

  protected:
    struct Impl;          // the KANG-D3 engine (d3_kang_gpu.cuh), defined in pair_d3_kang.cu
    Impl *impl;

    double rthr, cnthr;   // squared cutoffs in internal (atomic) units, set from the Angstrom input
    int damping;          // kangd3::DAMP_* request code: zero, BJ, zerom, bjm
    std::string functional;
    int use_fp64;         // 0 = single precision kernels, 1 = double precision kernels
    int use_gpu;          // 1 = CUDA GPU (default), 0 = host CPU (OpenMP)
    int kernel_mode;      // 0 = thread, 1 = block, 2 = auto (default)
    int tpa_fixed;        // threads per atom from the keyword threads_per_atom (0 = not set)
    double cell_width;    // target cell width in Angstrom; <= 0 means automatic
    int prune;            // per-atom pruning of neighbor cells: 0 no, 1 yes, 2 auto
    int retune;           // kernel auto measures again when the time per call drifts
    int fast_math;        // 1 = BJ pair term without sqrt
    int atm;              // 1 = add the three-body (ATM) term
    double rthr3;         // squared ATM cutoff in internal units (0 = not set)
    int timing;           // 1 = print time spent in each pass at the end of the run

    std::vector<int> type0;   // 0-based atom types passed to the engine

    void allocate();
    void compute_device_bridge(int n, const void *d_pos, int pos_stride_atom, int pos_stride_comp,
                               bool pos_fp32, const int *d_types, void *d_forces,
                               int force_stride_atom, int force_stride_comp, bool force_fp32,
                               double *d_eatom, double *d_vatom, int vatom_stride_atom, int vatom_stride_comp,
                               bool need_ev, bool eflag_global_in, bool vflag_global_in,
                               void *cuda_stream);
};

}    // namespace LAMMPS_NS

#endif
#endif
