/* kangd3.h -- C API of the KANG-D3 library (libkangd3.so).
   GNU General Public License version 2 (see LICENSE). Author: Huiyeol Lee, polar2251@pusan.ac.kr
   Part of KANG-D3 (https://github.com/dilab-pnu/KANG-D3).

   Units: Angstrom in, eV / eV/Angstrom out. All functions returning int give 0 on success and
   -1 on error; kangd3_error() then returns the message. Not thread safe per handle. */
#ifndef KANGD3_H
#define KANGD3_H

#if defined(_WIN32)
#  ifdef KANGD3_BUILDING_DLL
#    define KANGD3_API __declspec(dllexport)
#  else
#    define KANGD3_API __declspec(dllimport)
#  endif
#else
#  define KANGD3_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kangd3_calc kangd3_calc;

KANGD3_API int kangd3_has_cuda(void);
KANGD3_API kangd3_calc *kangd3_new(void);
KANGD3_API void kangd3_free(kangd3_calc *c);
KANGD3_API const char *kangd3_error(const kangd3_calc *c);

/* damping: "bj", "original", "zerom" or "bjm" (aliases "damp_bj", "damp_zero", "damp_zerom", "damp_bjm"); functional: e.g. "pbe" */
KANGD3_API int kangd3_set_method(kangd3_calc *c, const char *damping, const char *functional);
/* dispersion and coordination-number cutoffs in Angstrom (defaults 50.2 and 20.0) */
KANGD3_API int kangd3_set_cutoffs(kangd3_calc *c, double cutoff, double cn_cutoff);
/* fp64: 0/1; kernel: 0 thread, 1 block, 2 auto; threads_per_atom: 0 or 1..512 (power of two);
   cell_width: Angstrom, <= 0 for automatic; use_gpu: 0 runs the same code on the CPU */
KANGD3_API int kangd3_set_options(kangd3_calc *c, int fp64, int kernel, int threads_per_atom, double cell_width,
                                  int use_gpu);
/* speed-ups. prune: skip neighbor cells out of range of each atom (same results): 0 off, 1 on,
   2 auto (default: on, unless kernel auto finds it slower); fast_math: BJ pair term without sqrt (results change in the last digits) */
KANGD3_API int kangd3_set_tuning(kangd3_calc *c, int prune, int fast_math);
/* three-body (Axilrod-Teller-Muto) term, s9 = 1: on 0/1; rcut3 in Angstrom (<= 0: min(21.1670904, cn_cutoff); 21.1670904 is the dftd3 value);
   rcut3 must not exceed the CN cutoff (error at compute) */
KANGD3_API int kangd3_set_atm(kangd3_calc *c, int on, double rcut3);
KANGD3_API int kangd3_set_timing(kangd3_calc *c, int on);
/* accumulated seconds of the ATM pass with timing on (not included in the "CN force" time of kangd3_timing) */
KANGD3_API double kangd3_timing_atm(const kangd3_calc *c);
/* atomic number of each atom type 0..ntypes-1 */
KANGD3_API int kangd3_set_elements(kangd3_calc *c, int ntypes, const int *Z);

/* positions [3n] (Angstrom), types [n] (0-based), lattice [9] rows a, b, c (Angstrom),
   origin [3] (Angstrom), pbc [3] (0/1). Non-periodic axes are automatically extended to enclose all atoms.
   Outputs: energy (eV), forces [3n] (eV/Angstrom), virial [6] (eV; xx yy zz xy xz yz,
   sum over pairs of r_ij (x) f_ij, LAMMPS convention), atom_energy [n] (eV). Any output pointer
   may be NULL. */
KANGD3_API int kangd3_compute(kangd3_calc *c, int n, const double *positions, const int *types, const double *lattice,
                              const double *origin, const int *pbc, double *energy, double *forces, double *virial,
                              double *atom_energy);

/* Device-pointer flags for kangd3_compute_device */
#define KANGD3_DEV_POS_FP32     (1 << 0)  /* d_positions is float* (default: double*) */
#define KANGD3_DEV_FORCE_FP32   (1 << 1)  /* d_forces is float* (default: double*) */
#define KANGD3_DEV_ACCUMULATE   (1 << 2)  /* add (+=) into d_forces / d_atom_energy / d_atom_virial */
#define KANGD3_DEV_TYPE_1BASED  (1 << 3)  /* d_types values are 1..ntypes (LAMMPS convention) */
#define KANGD3_DEV_EV_ON_DEVICE (1 << 4)  /* out_energy (double[1]) & out_virial (double[6]) are GPU pointers */
#define KANGD3_DEV_SYNC_CHECK   (1 << 5)  /* synchronize stream and check device error flag even if energy is off */

/* Zero-copy device-pointer entry point (GPU mode only; fails with -1 when use_gpu == 0).
   d_positions [n,3] (Angstrom) and d_forces [n,3] (eV/Angstrom) accept arbitrary positive strides
   (atom_stride, comp_stride). d_types [n] is a device int32 array (0-based unless TYPE_1BASED).
   d_atom_energy [n] and d_atom_virial [n,6] (eV) are optional device double arrays.
   out_energy (double[1]) and out_virial (double[6]) are host pointers by default, or device
   pointers when KANGD3_DEV_EV_ON_DEVICE is set. cuda_stream is a cudaStream_t (NULL = default). */
KANGD3_API int kangd3_compute_device(
    kangd3_calc *c, int n,
    const void *d_positions, int pos_stride_atom, int pos_stride_comp,
    const int *d_types,
    const double *lattice, const double *origin, const int *pbc,
    void *out_energy,
    void *d_forces, int force_stride_atom, int force_stride_comp,
    void *out_virial,
    double *d_atom_energy,
    double *d_atom_virial, int vatom_stride_atom, int vatom_stride_comp,
    int flags, void *cuda_stream);

/* threads per atom used by the last compute */
KANGD3_API int kangd3_threads_per_atom(const kangd3_calc *c);
/* 1 while kernel auto is still timing candidates (the results of these calls are valid, only slower) */
KANGD3_API int kangd3_tuning(const kangd3_calc *c);
/* active cell width in Angstrom (either fixed or currently selected by kernel auto) */
KANGD3_API double kangd3_cell_width(const kangd3_calc *c);
/* active cell-pruning flag (0 off, 1 on) */
KANGD3_API int kangd3_prune(const kangd3_calc *c);
/* active VdwMinBlocks occupancy-cap choice for fp32 (0 compiler choice, 1 capped 8/10 blocks/SM) */
KANGD3_API int kangd3_vdw_cap(const kangd3_calc *c);
/* number of deduplicated internal element slots after kangd3_set_elements */
KANGD3_API int kangd3_unique_elements(const kangd3_calc *c);
/* monotonic counter incremented whenever neighbor cell offsets are rebuilt */
KANGD3_API long kangd3_offsets_gen(const kangd3_calc *c);
/* on = 0: kangd3_compute returns forces only (energy, virial and atom energies are NaN); faster pair loop */
KANGD3_API int kangd3_set_energy(kangd3_calc *c, int on);
/* accumulated timing (s): host cell list, upload, CN (includes fused weights on GPU), weights (CPU), two-body, CN force, download */
KANGD3_API long kangd3_timing(const kangd3_calc *c, double *t7);

#ifdef __cplusplus
}
#endif
#endif
