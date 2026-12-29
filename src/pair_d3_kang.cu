/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   This file is distributed under the terms of the GNU General Public
   License version 2 (see LICENSE). Contributing author: Huiyeol Lee
   (Pusan National University), polar2251@pusan.ac.kr
   KANG-D3: Kernel-Accelerated, N-linear GPU DFT-D3, https://github.com/dilab-pnu/KANG-D3

   pair_style d3/kang : DFT-D3 two-body and optional three-body (ATM) dispersion on one GPU with a cell list.

   The physics is in d3_kang_core.h, the CUDA kernels and device buffers in d3_kang_gpu.cuh
   (shared with the standalone library in lib/). This file only connects them to LAMMPS:
   settings, element types, and adding forces, energy and virial to LAMMPS.
------------------------------------------------------------------------- */

#if defined(KANGD3_CPU_ONLY) && KANGD3_CPU_ONLY != 1
#error "KANGD3_CPU_ONLY must be undefined or set to 1"
#endif
#if defined(KANGD3_CPU_ONLY) && defined(__CUDACC__)
#error "KANGD3_CPU_ONLY cannot be combined with a CUDA compiler (__CUDACC__)"
#endif

#include "pair_d3_kang.h"

#ifndef KANGD3_CPU_ONLY
#include <cuda_runtime.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "update.h"
#include "utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "d3_kang_pars.h"       // KANGD3_R0AB_TABLE, KANGD3_C6AB_TABLE (must come before d3_kang_core.h)
#include "d3_kang_core.h"

#include "d3_kang_gpu.cuh"

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

struct PairD3Kang::Impl {
    kangd3::Engine eng;
};

/* ---------------------------------------------------------------------- */

PairD3Kang::PairD3Kang(LAMMPS *lmp) : Pair(lmp), impl(new Impl) {
    single_enable = 0;
    restartinfo = 0;
    one_coeff = 1;
    manybody_flag = 1;
    no_virial_fdotr_compute = 1;      // the virial is tallied explicitly

    // VASP defaults (50.2 A, 20.0 A); settings() always sets these
    rthr = (50.2 / kangd3::AU_TO_ANG) * (50.2 / kangd3::AU_TO_ANG);
    cnthr = (20.0 / kangd3::AU_TO_ANG) * (20.0 / kangd3::AU_TO_ANG);
    damping = kangd3::DAMP_BJ;
    use_fp64 = 0;
    use_gpu = 1;
    kernel_mode = 2;          // auto
    tpa_fixed = 0;
    cell_width = -1.0;
    prune = 2;
    retune = 1;
    fast_math = 1;
    atm = 0;
    rthr3 = 0.0;
    timing = 0;
}

/* ---------------------------------------------------------------------- */

PairD3Kang::~PairD3Kang() {
    const kangd3::Engine &g = impl->eng;
    if (timing && g.ncalls > 0 && comm->me == 0) {
        const double *t = g.t;
        const double total = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + g.t_atm;
        utils::logmesg(lmp,
            "pair d3/kang timing over {} calls ({}, {}, {} thread(s) per atom, cells {}x{}x{}, offsets cn {} vdw {}):\n"
            "  total {:.4f} s  ({:.3f} ms per call)\n"
            "  host cell list {:.4f} | upload {:.4f} | CN {:.4f} | weights {:.4f} | "
            "two-body {:.4f} | ATM {:.4f} | CN force {:.4f} | download {:.4f}\n",
            g.ncalls, use_gpu ? "GPU" : "CPU", use_fp64 ? "fp64" : "fp32", g.tpa_used, g.nc_last[0], g.nc_last[1], g.nc_last[2],
            g.noff_cn_last, g.noff_vdw_last, total, 1.0e3 * total / g.ncalls,
            t[0], t[1], t[2], t[3], t[4], g.t_atm, t[5], t[6]);
    }
    if (timing && use_gpu && g.dev_mem_used_mib >= 0 && comm->me == 0)
        utils::logmesg(lmp, "pair d3/kang: GPU memory in use after the first call: {} MiB (whole device)\n",
                       g.dev_mem_used_mib);
    if (timing && g.ntune_calls > 0 && comm->me == 0)
        utils::logmesg(lmp, "pair d3/kang: {} kernel auto measurement call(s), {:.4f} s, not included above\n",
                       g.ntune_calls, g.t_tune);
    if (!g.tune_log.empty() && comm->me == 0) utils::logmesg(lmp, "pair d3/kang: {}\n", g.tune_log);
    if (g.nretune > 0 && comm->me == 0)
        utils::logmesg(lmp, "pair d3/kang: measured again {} time(s) after the time per call drifted\n", g.nretune);
    if (allocated) {
        memory->destroy(setflag);
        memory->destroy(cutsq);
    }
    delete impl;
}

/* ---------------------------------------------------------------------- */

void PairD3Kang::allocate() {
    allocated = 1;
    const int np1 = atom->ntypes + 1;
    memory->create(setflag, np1, np1, "pair:setflag");
    for (int i = 1; i < np1; i++)
        for (int j = i; j < np1; j++) setflag[i][j] = 0;
    memory->create(cutsq, np1, np1, "pair:cutsq");
}

/* ----------------------------------------------------------------------
   pair_style d3/kang damping functional [keyword value ...]
     damping     : bj (Becke-Johnson), original (zero damping), bjm or zerom (modified damping, D3M);
                   damp_bj and damp_zero are accepted as aliases
     functional  : e.g. pbe
   keywords:
     cutoff      : dispersion cutoff in Angstrom (default 50.2, as VDW_RADIUS in VASP)
     cn_cutoff   : coordination-number cutoff in Angstrom (default 20.0, as VDW_CNRADIUS in VASP)
     precision   : fp32 (default) or fp64
     kernel      : auto (default): threads per atom (1 to 512) measured on the first calls via
                   dual-anchor step expansion (seeds around b_low = occupancy-limited resident
                   threads, expanding to {b_low/4, b_low/2, b_low, b_high, 2*b_high} when hardware
                   SM capacity b_high > 2*b_low in low-occupancy regimes such as fp64, then stepping
                   outward by 2x or 1/2x while improving by >= 2 %);
                   block: 128 threads per atom; thread: 1 thread per atom
     threads_per_atom : fix the number of threads per atom (1, 2, 4, ..., 512); overrides kernel
     cell        : target cell width in Angstrom (default: with kernel auto, {0.5, 0.4, 0.25} x
                   max(cn_cutoff, 0.421637 * cutoff) are timed and the fastest is kept;
                   otherwise 0.5 x max(cn_cutoff, 0.421637 * cutoff), i.e. half the CN cutoff at defaults)
     prune       : auto (default), yes or no: skip neighbor cells out of range of each atom (same results);
                   auto = yes, but kernel auto times it off and on and keeps the faster
     retune      : yes (default) or no: kernel auto measures again when the time per call drifts by 15 %
     three_body  : yes or no (default no): add the three-body (Axilrod-Teller-Muto) term, s9 = 1
     rcut3       : ATM cutoff in Angstrom (default 21.1670904 = 40 Bohr as in dftd3, or the CN cutoff if that is smaller);
                   must not exceed cn_cutoff. For dftd3 parity set cn_cutoff 21.1670904.
     timing      : yes or no (default no)
------------------------------------------------------------------------- */

void PairD3Kang::settings(int narg, char **arg) {
    const char *usage = "pair_style d3/kang damping functional [cutoff R] [cn_cutoff R] "
                        "[precision fp32|fp64] [device gpu|cpu] [kernel auto|block|thread] [threads_per_atom N] [cell W] [prune auto|yes|no] [retune yes|no] [math strict|fast] [three_body yes|no] [rcut3 R] [timing yes|no]";
    if (narg < 2) error->all(FLERR, "Illegal pair_style d3/kang command. Usage: {}", usage);

    // defaults: VASP DFT-D3 cutoffs, in Angstrom (reset all optional flags when pair_style is reissued)
    const int prev_gpu = use_gpu;
    double rcut_ang = 50.2, rcn_ang = 20.0, rcut3_ang = -1.0;
    bool kernel_explicit = false;
    use_fp64 = 0;
    use_gpu = 1;
    kernel_mode = 2;
    tpa_fixed = 0;
    cell_width = -1.0;
    prune = 2;
    retune = 1;
    fast_math = 1;
    atm = 0;
    rthr3 = 0.0;
    timing = 0;
    impl->eng.reset_tuning();

    if (utils::is_double(arg[0]))
        error->all(FLERR, "pair d3/kang: give the cutoffs as keywords in Angstrom, e.g. "
                          "pair_style d3/kang bj pbe cutoff 50.2 cn_cutoff 20.0. Usage: {}", usage);
    int iarg = 0;

    const std::string damp_name = arg[iarg];
    if (damp_name == "bj" || damp_name == "damp_bj") damping = kangd3::DAMP_BJ;
    else if (damp_name == "original" || damp_name == "damp_zero") damping = kangd3::DAMP_ZERO;
    else if (damp_name == "zerom" || damp_name == "damp_zerom") damping = kangd3::DAMP_ZEROM;
    else if (damp_name == "bjm" || damp_name == "damp_bjm") damping = kangd3::DAMP_BJM;
    else error->all(FLERR, "pair d3/kang: unknown damping {} (supported: bj, original, zerom, bjm; aliases damp_bj, damp_zero, damp_zerom, damp_bjm)",
                    damp_name);

    functional = arg[iarg + 1];
    if (!impl->eng.set_damping(damping, functional))
        error->all(FLERR, "pair d3/kang: functional {} unknown for {}", functional, damp_name);

    iarg += 2;
    while (iarg < narg) {
        if (iarg + 1 >= narg) error->all(FLERR, "pair d3/kang: missing value for keyword {}", arg[iarg]);
        const std::string key = arg[iarg], val = arg[iarg + 1];
        if (key == "cutoff" || key == "cn_cutoff") {
            const double r = utils::numeric(FLERR, val, false, lmp);
            if (!std::isfinite(r) || r <= 0.0) error->all(FLERR, "pair d3/kang: {} must be finite and positive", key);
            (key == "cutoff" ? rcut_ang : rcn_ang) = r;
        } else if (key == "precision") {
            if (val == "fp32") use_fp64 = 0;
            else if (val == "fp64") use_fp64 = 1;
            else error->all(FLERR, "pair d3/kang: precision must be fp32 or fp64");
        } else if (key == "device") {
            if (val == "gpu") use_gpu = 1;
            else if (val == "cpu") use_gpu = 0;
            else error->all(FLERR, "pair d3/kang: device must be gpu or cpu");
        } else if (key == "kernel") {
            kernel_explicit = true;
            if (val == "thread") kernel_mode = 0;
            else if (val == "block") kernel_mode = 1;
            else if (val == "auto") kernel_mode = 2;
            else error->all(FLERR, "pair d3/kang: kernel must be auto, block or thread");
        } else if (key == "threads_per_atom") {
            tpa_fixed = utils::inumeric(FLERR, val, false, lmp);
            if (tpa_fixed < 1 || tpa_fixed > KANGD3_MAX_TPA || (tpa_fixed & (tpa_fixed - 1)) != 0)
                error->all(FLERR, "pair d3/kang: threads_per_atom must be 1, 2, 4, ..., 512");
        } else if (key == "cell") {
            cell_width = utils::numeric(FLERR, val, false, lmp);
            if (!std::isfinite(cell_width) || cell_width <= 0.0)
                error->all(FLERR, "pair d3/kang: cell width must be finite and positive");
        } else if (key == "prune") {
            prune = (val == "auto") ? 2 : utils::logical(FLERR, val, false, lmp);
        } else if (key == "retune") {
            retune = utils::logical(FLERR, val, false, lmp);
        } else if (key == "math") {
            if (val == "fast") fast_math = 1;
            else if (val == "strict") fast_math = 0;
            else error->all(FLERR, "pair d3/kang: math must be strict or fast");
        } else if (key == "three_body") {
            atm = utils::logical(FLERR, val, false, lmp);
        } else if (key == "rcut3") {
            rcut3_ang = utils::numeric(FLERR, val, false, lmp);
            if (!std::isfinite(rcut3_ang) || rcut3_ang <= 0.0)
                error->all(FLERR, "pair d3/kang: rcut3 must be finite and positive");
        } else if (key == "timing") {
            timing = utils::logical(FLERR, val, false, lmp);
        } else {
            error->all(FLERR, "pair d3/kang: unknown keyword {}. Usage: {}", key, usage);
        }
        iarg += 2;
    }

#ifdef KANGD3_CPU_ONLY
    if (use_gpu)
        error->all(FLERR, "pair d3/kang: GPU mode is not available in this CPU-only build; pass 'device cpu'");
#endif
    if (prev_gpu != use_gpu) {
        impl->eng.invalidate_device();
        impl->eng.reset_tuning();
    }
    impl->eng.use_gpu = (use_gpu != 0);

    // internal units are atomic units (Bohr, Hartree); only squared cutoffs are kept
    const double rc = rcut_ang / kangd3::AU_TO_ANG, rn = rcn_ang / kangd3::AU_TO_ANG;
    rthr = rc * rc;
    cnthr = rn * rn;
    if (comm->me == 0) {
        if (use_gpu) {
            utils::logmesg(lmp, "pair d3/kang: device gpu, cutoff {:.4f} A, CN cutoff {:.4f} A\n", rcut_ang, rcn_ang);
        } else {
#ifdef _OPENMP
            const int nthr = omp_get_max_threads();
#else
            const int nthr = 1;
#endif
            utils::logmesg(lmp, "pair d3/kang: device cpu ({} OpenMP thread(s)), cutoff {:.4f} A, CN cutoff {:.4f} A\n",
                           nthr, rcut_ang, rcn_ang);
            if (kernel_explicit || tpa_fixed > 0)
                error->warning(FLERR, "pair d3/kang: device cpu ignores GPU kernel/threads_per_atom options");
        }
    }
    rthr3 = 0.0;
    if (!atm && rcut3_ang > 0.0)
        error->all(FLERR, "pair d3/kang: rcut3 cannot be set when three_body is no");
    if (atm) {
        const double rc3_dftd3 = 40.0 * kangd3::AU_TO_ANG;      // 21.1670904 A
        if (rcut3_ang < 0.0) rcut3_ang = std::min(rc3_dftd3, rcn_ang);
        if (rcut3_ang > rcn_ang * (1.0 + 1.0e-12))
            error->all(FLERR, "pair d3/kang: rcut3 ({:.4f} A) must not exceed cn_cutoff ({:.4f} A)", rcut3_ang, rcn_ang);
        if (rcut3_ang > rcn_ang) rcut3_ang = rcn_ang;
        rthr3 = (rcut3_ang / kangd3::AU_TO_ANG) * (rcut3_ang / kangd3::AU_TO_ANG);
        if (comm->me == 0)
            utils::logmesg(lmp, "pair d3/kang: three-body (ATM) term on, cutoff {:.4f} A\n", rcut3_ang);
    }
}

/* ----------------------------------------------------------------------
   pair_coeff * * element1 element2 ...   (one element per atom type)
------------------------------------------------------------------------- */

void PairD3Kang::coeff(int narg, char **arg) {
    if (!allocated) allocate();

    const int ntypes = atom->ntypes;
    if (narg != ntypes + 2) error->all(FLERR, "pair d3/kang: pair_coeff needs: * * element1 element2 ...");
    if (strcmp(arg[0], "*") != 0 || strcmp(arg[1], "*") != 0)
        error->all(FLERR, "pair d3/kang: pair_coeff must start with * *");

    std::vector<int> Z(ntypes);
    for (int i = 0; i < ntypes; i++) {
        Z[i] = kangd3::atomic_number(arg[i + 2]);
        if (Z[i] < 0) error->all(FLERR, "pair d3/kang: element {} is not supported (H to Pu)", arg[i + 2]);
    }
    impl->eng.set_elements(Z);

    for (int i = 1; i <= ntypes; i++)
        for (int j = 1; j <= ntypes; j++) setflag[i][j] = 1;
}

/* ---------------------------------------------------------------------- */

double PairD3Kang::init_one(int i, int j) {
    if (setflag[i][j] == 0) error->all(FLERR, "All pair coeffs are not set");
    return 0.0;      // D3 does not use the LAMMPS neighbor list
}

/* ---------------------------------------------------------------------- */

void PairD3Kang::init_style() {
    if (comm->nprocs != 1) error->all(FLERR, "pair d3/kang runs on a single MPI process only");
    if (strcmp(update->unit_style, "metal") != 0) error->all(FLERR, "pair d3/kang requires units metal");
    if (!impl->eng.ready()) error->all(FLERR, "pair d3/kang: pair_coeff has not been set");

    kangd3::Engine &g = impl->eng;
    g.on_error = [this](const std::string &msg) { error->one(FLERR, "pair d3/kang: {}", msg); };
    g.rthr = rthr;
    g.cnthr = cnthr;
    g.use_fp64 = use_fp64;
    g.use_gpu = (use_gpu != 0);
#ifdef KANGD3_CPU_ONLY
    if (g.use_gpu)
        error->all(FLERR, "pair d3/kang: GPU mode is not available in this CPU-only build; pass 'device cpu'");
#endif
    g.kernel_mode = kernel_mode;
    g.tpa_fixed = tpa_fixed;
    g.cell_width_bohr = (cell_width > 0.0) ? cell_width / kangd3::AU_TO_ANG : -1.0;
    g.prune = prune;
    g.retune = retune;
    g.fast_math = fast_math;
    g.atm = atm;
    g.rthr3 = rthr3;
    g.timing = timing;
    g.init_device();
    // d3/kang builds its own GPU cell list and does not use a LAMMPS neighbor list
}

/* ---------------------------------------------------------------------- */

void PairD3Kang::compute(int eflag, int vflag) {
    ev_init(eflag, vflag);
    const int n = atom->nlocal;
    if (n == 0) return;
    kangd3::Engine &g = impl->eng;

    double lat[9] = {
        domain->xprd, 0.0, 0.0,
        domain->xy, domain->yprd, 0.0,
        domain->xz, domain->yz, domain->zprd};
    const int periodic[3] = {domain->xperiodic, domain->yperiodic, domain->zperiodic};
    const double origin[3] = {domain->boxlo[0], domain->boxlo[1], domain->boxlo[2]};
    type0.resize(n);
    for (int i = 0; i < n; i++) type0[i] = atom->type[i] - 1;
    const bool need_ev = eflag_either || vflag_either;      // otherwise the 7n energy/virial values stay on the GPU
    g.need_ev = need_ev;
    g.compute(n, &atom->x[0][0], type0.data(), lat, origin, periodic);

    const double fconv = kangd3::AU_TO_EV / kangd3::AU_TO_ANG;
    const double econv = kangd3::AU_TO_EV;
    const std::vector<int> &order = g.order();
    double **f = atom->f;
    double esum = 0.0;
    double vsum[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int s = 0; s < n; s++) {
        const int i = order[s];
        const double *fs = &g.f_host[3 * static_cast<size_t>(s)];
        if (!std::isfinite(fs[0]) || !std::isfinite(fs[1]) || !std::isfinite(fs[2]))
            error->one(FLERR, "pair d3/kang: non-finite energy, force or virial (overlapping atoms?)");
        f[i][0] += fs[0] * fconv;
        f[i][1] += fs[1] * fconv;
        f[i][2] += fs[2] * fconv;
        if (!need_ev) continue;
        const double *evs = &g.ev_host[7 * static_cast<size_t>(s)];
        for (int c = 0; c < 7; c++)
            if (!std::isfinite(evs[c]))
                error->one(FLERR, "pair d3/kang: non-finite energy, force or virial (overlapping atoms?)");
        esum += evs[0];
        for (int c = 0; c < 6; c++) vsum[c] += evs[1 + c];
        if (eflag_atom) eatom[i] += evs[0] * econv;
        if (vflag_atom)
            for (int c = 0; c < 6; c++) vatom[i][c] += evs[1 + c] * econv;
    }
    if (eflag_global) eng_vdwl += esum * econv;
    if (vflag_global)
        for (int c = 0; c < 6; c++) virial[c] += vsum[c] * econv;     // order xx yy zz xy xz yz
}

/* ---------------------------------------------------------------------- */

void PairD3Kang::compute_device_bridge(int n, const void *d_pos, int pos_stride_atom, int pos_stride_comp,
                                       bool pos_fp32, const int *d_types, void *d_forces,
                                       int force_stride_atom, int force_stride_comp, bool force_fp32,
                                       double *d_eatom, double *d_vatom, int vatom_stride_atom, int vatom_stride_comp,
                                       bool need_ev, bool eflag_global_in, bool vflag_global_in,
                                       void *cuda_stream) {
#ifdef KANGD3_CPU_ONLY
    (void)n; (void)d_pos; (void)pos_stride_atom; (void)pos_stride_comp; (void)pos_fp32;
    (void)d_types; (void)d_forces; (void)force_stride_atom; (void)force_stride_comp; (void)force_fp32;
    (void)d_eatom; (void)d_vatom; (void)vatom_stride_atom; (void)vatom_stride_comp;
    (void)need_ev; (void)eflag_global_in; (void)vflag_global_in; (void)cuda_stream;
    error->all(FLERR, "pair d3/kang/kk requires a CUDA build (not available in CPU-only build)");
#else
    if (n <= 0) return;
    if (!d_pos || !d_types || !d_forces)
        error->one(FLERR, "pair d3/kang/kk: null device pointer");
    if (pos_stride_atom <= 0 || pos_stride_comp <= 0 || force_stride_atom <= 0 || force_stride_comp <= 0)
        error->one(FLERR, "pair d3/kang/kk: non-positive device view stride");
    if (d_vatom && (vatom_stride_atom <= 0 || vatom_stride_comp <= 0))
        error->one(FLERR, "pair d3/kang/kk: non-positive vatom view stride");

    double lat[9] = {
        domain->xprd, 0.0, 0.0,
        domain->xy, domain->yprd, 0.0,
        domain->xz, domain->yz, domain->zprd};
    const int periodic[3] = {domain->xperiodic, domain->yperiodic, domain->zperiodic};
    const double origin[3] = {domain->boxlo[0], domain->boxlo[1], domain->boxlo[2]};

    kangd3::DeviceIO io{};
    io.d_pos = d_pos;
    io.pos_stride_atom = pos_stride_atom;
    io.pos_stride_comp = pos_stride_comp;
    io.pos_fp32 = pos_fp32;
    io.d_types = d_types;
    io.type_offset = 1;           // LAMMPS atom->type is 1-based
    io.d_forces = d_forces;
    io.force_stride_atom = force_stride_atom;
    io.force_stride_comp = force_stride_comp;
    io.force_fp32 = force_fp32;
    io.accumulate = true;
    io.out_energy = eflag_global_in ? static_cast<void *>(&eng_vdwl) : nullptr;
    io.out_virial = vflag_global_in ? static_cast<void *>(virial) : nullptr;
    io.ev_on_device = false;
    io.d_atom_energy = d_eatom;
    io.d_atom_virial = d_vatom;
    io.vatom_stride_atom = vatom_stride_atom;
    io.vatom_stride_comp = vatom_stride_comp;
    io.sync_check = (d_eatom != nullptr || d_vatom != nullptr);
    io.stream = static_cast<cudaStream_t>(cuda_stream);

    kangd3::Engine &g = impl->eng;
    g.need_ev = need_ev;
    g.compute_device(n, io, lat, origin, periodic);
#endif
}

/* ---------------------------------------------------------------------- */

