/* kangd3_capi.cu -- C API of the KANG-D3 library (see kangd3.h).
   GNU General Public License version 2 (see LICENSE). Author: Huiyeol Lee, polar2251@pusan.ac.kr
   Part of KANG-D3 (https://github.com/dilab-pnu/KANG-D3). */

#include "kangd3.h"

#include "d3_kang_pars.h"
#include "d3_kang_core.h"
#include "d3_kang_gpu.cuh"

#include <cmath>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

struct kangd3_calc {
    kangd3::Engine eng;
    std::string err;
    double rcut3 = 0.0;           // ATM cutoff in Angstrom; <= 0: min(21.1670904, CN cutoff)
};

namespace {
template <typename F>
int guarded(kangd3_calc *c, F &&f) {
    if (!c) return -1;
    try {
        f();
        c->err.clear();
        return 0;
    } catch (const std::exception &e) {
        c->err = e.what();
    } catch (...) {
        c->err = "unknown error";
    }
    return -1;
}
void validate_box_and_set_rthr3(kangd3_calc *c, const double *lattice, const double *origin, const int *pbc) {
    if (!lattice || !origin || !pbc) throw std::runtime_error("lattice, origin and pbc are required");
    for (int d = 0; d < 3; d++) {
        if (pbc[d] != 0 && pbc[d] != 1) throw std::runtime_error("pbc flags must be 0 or 1");
        if (!std::isfinite(origin[d])) throw std::runtime_error("non-finite box origin");
    }
    for (int k = 0; k < 9; k++)
        if (!std::isfinite(lattice[k])) throw std::runtime_error("non-finite lattice vector");
    kangd3::Engine &g = c->eng;
    if (g.atm) {                          // rthr3 follows the cutoffs set so far
        const double rn = std::sqrt(g.cnthr);
        const double r = c->rcut3 > 0.0 ? c->rcut3 / kangd3::AU_TO_ANG : std::min(21.1670904 / kangd3::AU_TO_ANG, rn);
        if (r >= rn && r <= rn * (1.0 + 1.0e-12)) g.rthr3 = g.cnthr;
        else g.rthr3 = r * r;
    }
}
}    // namespace

extern "C" {

int kangd3_has_cuda(void) {
#ifdef KANGD3_CPU_ONLY
    return 0;
#else
    return 1;
#endif
}

kangd3_calc *kangd3_new(void) {
    try {
        return new kangd3_calc;
    } catch (...) {
        return nullptr;
    }
}

void kangd3_free(kangd3_calc *c) { delete c; }

const char *kangd3_error(const kangd3_calc *c) { return c ? c->err.c_str() : "null handle"; }

int kangd3_set_method(kangd3_calc *c, const char *damping, const char *functional) {
    return guarded(c, [&] {
        const std::string d = damping ? damping : "", fn = functional ? functional : "";
        int type;
        if (d == "bj" || d == "damp_bj") type = kangd3::DAMP_BJ;
        else if (d == "original" || d == "damp_zero" || d == "zero") type = kangd3::DAMP_ZERO;
        else if (d == "zerom" || d == "damp_zerom") type = kangd3::DAMP_ZEROM;
        else if (d == "bjm" || d == "damp_bjm") type = kangd3::DAMP_BJM;
        else throw std::runtime_error("unknown damping " + d + " (bj, original, zerom, bjm)");
        if (!c->eng.set_damping(type, fn)) throw std::runtime_error("functional " + fn + " unknown for " + d);
        c->eng.reset_tuning();
    });
}

int kangd3_set_cutoffs(kangd3_calc *c, double cutoff, double cn_cutoff) {
    return guarded(c, [&] {
        if (!std::isfinite(cutoff) || !std::isfinite(cn_cutoff) || !(cutoff > 0.0) || !(cn_cutoff > 0.0))
            throw std::runtime_error("cutoffs must be finite and positive");
        const double rc = cutoff / kangd3::AU_TO_ANG, rn = cn_cutoff / kangd3::AU_TO_ANG;
        c->eng.rthr = rc * rc;
        c->eng.cnthr = rn * rn;
        c->eng.reset_tuning();                // new cutoffs: measure again
    });
}

int kangd3_set_options(kangd3_calc *c, int fp64, int kernel, int threads_per_atom, double cell_width, int use_gpu) {
    return guarded(c, [&] {
        if ((fp64 != 0 && fp64 != 1) || (use_gpu != 0 && use_gpu != 1))
            throw std::runtime_error("fp64 and use_gpu must be 0 or 1");
#ifdef KANGD3_CPU_ONLY
        if (use_gpu != 0)
            throw std::runtime_error("GPU mode is not available in this CPU-only build; pass device=\"cpu\" / use_gpu=0");
#endif
        if (kernel < 0 || kernel > 2) throw std::runtime_error("kernel must be 0 (thread), 1 (block) or 2 (auto)");
        const int t = threads_per_atom;
        if (t != 0 && (t < 1 || t > KANGD3_MAX_TPA || (t & (t - 1)) != 0))
            throw std::runtime_error("threads_per_atom must be 0 or 1, 2, 4, ..., 512");
        if (!std::isfinite(cell_width)) throw std::runtime_error("cell_width must be finite");
        kangd3::Engine &g = c->eng;
        g.use_fp64 = fp64 ? 1 : 0;
        g.kernel_mode = kernel;
        g.tpa_fixed = t;
        g.cell_width_bohr = (cell_width > 0.0) ? cell_width / kangd3::AU_TO_ANG : -1.0;
        if (g.use_gpu != (use_gpu != 0)) {
            g.invalidate_device();
        }
        g.use_gpu = use_gpu != 0;
        g.reset_tuning();                     // new options: measure again
    });
}

int kangd3_set_atm(kangd3_calc *c, int on, double rcut3) {
    return guarded(c, [&] {
        if (!std::isfinite(rcut3)) throw std::runtime_error("rcut3 must be finite");
        c->eng.atm = on != 0;
        c->rcut3 = (rcut3 > 0.0) ? rcut3 : 0.0;
        c->eng.reset_tuning();
    });
}

int kangd3_set_tuning(kangd3_calc *c, int prune, int fast_math) {
    return guarded(c, [&] {
        if (prune < 0 || prune > 2) throw std::runtime_error("prune must be 0, 1, or 2");
        c->eng.prune = (prune == 2) ? 2 : (prune != 0);
        c->eng.fast_math = fast_math != 0;
        c->eng.reset_tuning();
    });
}

int kangd3_set_energy(kangd3_calc *c, int on) {
    return guarded(c, [&] { c->eng.need_ev = on != 0; });
}

int kangd3_set_timing(kangd3_calc *c, int on) {
    return guarded(c, [&] { c->eng.timing = on != 0; });
}

int kangd3_set_elements(kangd3_calc *c, int ntypes, const int *Z) {
    return guarded(c, [&] {
        if (ntypes <= 0 || !Z) throw std::runtime_error("no elements given");
        std::vector<int> z(Z, Z + ntypes);
        for (int v : z)
            if (v < 1 || v > 94) throw std::runtime_error("atomic number " + std::to_string(v) + " not supported (1-94)");
        c->eng.set_elements(z);
    });
}

int kangd3_compute(kangd3_calc *c, int n, const double *positions, const int *types, const double *lattice,
                   const double *origin, const int *pbc, double *energy, double *forces, double *virial,
                   double *atom_energy) {
    return guarded(c, [&] {
        if (n < 0 || (n > 0 && (!positions || !types))) throw std::runtime_error("no atoms given");
        if (static_cast<long long>(n) * kangd3::MAXC > INT_MAX) throw std::runtime_error("atom count out of range");
        kangd3::Engine &g = c->eng;
#ifdef KANGD3_CPU_ONLY
        if (g.use_gpu)
            throw std::runtime_error("GPU mode is not available in this CPU-only build; pass device=\"cpu\" / use_gpu=0");
#endif
        if (n > 0 && !g.ready()) throw std::runtime_error("elements or damping not set");
        validate_box_and_set_rthr3(c, lattice, origin, pbc);
        for (size_t k = 0; k < 3 * static_cast<size_t>(n); k++)
            if (!std::isfinite(positions[k])) throw std::runtime_error("non-finite atom position");
        for (int s = 0; s < n; s++)
            if (types[s] < 0 || types[s] >= g.ntypes())
                throw std::runtime_error("atom " + std::to_string(s) + ": type " + std::to_string(types[s]) +
                                         " is outside 0.." + std::to_string(g.ntypes() - 1));
        g.compute(n, positions, types, lattice, origin, pbc);
        for (double x : g.f_host)
            if (!std::isfinite(x))
                throw std::runtime_error("non-finite energy, force or virial (overlapping atoms?)");
        if (g.need_ev)
            for (double x : g.ev_host)
                if (!std::isfinite(x))
                    throw std::runtime_error("non-finite energy, force or virial (overlapping atoms?)");

        const double fconv = kangd3::AU_TO_EV / kangd3::AU_TO_ANG, econv = kangd3::AU_TO_EV;
        const std::vector<int> &order = g.order();
        double e = 0.0, vs[6] = {0, 0, 0, 0, 0, 0};
        for (int s = 0; s < n; s++) {
            const int i = order[s];
            const double *fs = &g.f_host[3 * static_cast<size_t>(s)];
            if (forces)
                for (int k = 0; k < 3; k++) forces[3 * static_cast<size_t>(i) + k] = fs[k] * fconv;
            if (!g.need_ev) continue;         // forces only (kangd3_set_energy(c, 0))
            const double *evs = &g.ev_host[7 * static_cast<size_t>(s)];
            if (atom_energy) atom_energy[i] = evs[0] * econv;
            e += evs[0];
            for (int k = 0; k < 6; k++) vs[k] += evs[1 + k];
        }
        if (!g.need_ev) {
            const double nanv = std::nan("");
            if (atom_energy)
                for (int i = 0; i < n; i++) atom_energy[i] = nanv;
            e = vs[0] = vs[1] = vs[2] = vs[3] = vs[4] = vs[5] = nanv;
        }
        if (energy) *energy = e * econv;
        if (virial)
            for (int k = 0; k < 6; k++) virial[k] = vs[k] * econv;
    });
}

int kangd3_compute_device(
    kangd3_calc *c, int n,
    const void *d_positions, int pos_stride_atom, int pos_stride_comp,
    const int *d_types,
    const double *lattice, const double *origin, const int *pbc,
    void *out_energy,
    void *d_forces, int force_stride_atom, int force_stride_comp,
    void *out_virial,
    double *d_atom_energy,
    double *d_atom_virial, int vatom_stride_atom, int vatom_stride_comp,
    int flags, void *cuda_stream) {
    return guarded(c, [&] {
        constexpr int ALL_FLAGS = KANGD3_DEV_POS_FP32 | KANGD3_DEV_FORCE_FP32 | KANGD3_DEV_ACCUMULATE |
                                  KANGD3_DEV_TYPE_1BASED | KANGD3_DEV_EV_ON_DEVICE | KANGD3_DEV_SYNC_CHECK;
        if (flags & ~ALL_FLAGS) throw std::runtime_error("unknown flags in kangd3_compute_device");
#ifdef KANGD3_CPU_ONLY
        (void)d_positions; (void)pos_stride_atom; (void)pos_stride_comp; (void)d_types;
        (void)lattice; (void)origin; (void)pbc; (void)out_energy; (void)d_forces;
        (void)force_stride_atom; (void)force_stride_comp; (void)out_virial;
        (void)d_atom_energy; (void)d_atom_virial; (void)vatom_stride_atom; (void)vatom_stride_comp;
        (void)cuda_stream; (void)n;
        throw std::runtime_error("kangd3_compute_device requires GPU mode (not available in CPU-only build)");
#else
        if (!c->eng.use_gpu) throw std::runtime_error("kangd3_compute_device requires GPU mode");
        if (n < 0 || (n > 0 && (!d_positions || !d_types))) throw std::runtime_error("no device atoms given");
        if (!lattice || !origin || !pbc) throw std::runtime_error("lattice, origin and pbc are required");
        if (n > 0 && (pos_stride_atom <= 0 || pos_stride_comp <= 0))
            throw std::runtime_error("position strides must be positive");
        if (n > 0 && d_forces) {
            if (force_stride_atom <= 0 || force_stride_comp <= 0)
                throw std::runtime_error("force strides must be positive");
            if (n > 1) {
                const bool ao_ok = (force_stride_atom >= 3 && force_stride_comp >= 1 &&
                                    force_stride_atom >= 3LL * force_stride_comp);
                const bool so_ok = (force_stride_comp >= n && force_stride_atom >= 1 &&
                                    force_stride_comp >= static_cast<long long>(n) * force_stride_atom);
                if (!ao_ok && !so_ok)
                    throw std::runtime_error("overlapping force strides");
            }
        }
        if (n > 0 && d_atom_virial) {
            if (vatom_stride_atom <= 0 || vatom_stride_comp <= 0)
                throw std::runtime_error("atom virial strides must be positive");
            if (n > 1) {
                const bool ao_ok = (vatom_stride_atom >= 6 && vatom_stride_comp >= 1 &&
                                    vatom_stride_atom >= 6LL * vatom_stride_comp);
                const bool so_ok = (vatom_stride_comp >= n && vatom_stride_atom >= 1 &&
                                    vatom_stride_comp >= static_cast<long long>(n) * vatom_stride_atom);
                if (!ao_ok && !so_ok)
                    throw std::runtime_error("overlapping atom virial strides");
            }
        }
        validate_box_and_set_rthr3(c, lattice, origin, pbc);
        kangd3::Engine &g = c->eng;
        kangd3::DeviceIO io;
        io.d_pos = d_positions;
        io.pos_stride_atom = pos_stride_atom;
        io.pos_stride_comp = pos_stride_comp;
        io.pos_fp32 = (flags & KANGD3_DEV_POS_FP32) != 0;
        io.d_types = d_types;
        io.type_offset = (flags & KANGD3_DEV_TYPE_1BASED) ? 1 : 0;
        io.d_forces = d_forces;
        io.force_stride_atom = force_stride_atom;
        io.force_stride_comp = force_stride_comp;
        io.force_fp32 = (flags & KANGD3_DEV_FORCE_FP32) != 0;
        io.accumulate = (flags & KANGD3_DEV_ACCUMULATE) != 0;
        io.out_energy = out_energy;
        io.out_virial = out_virial;
        io.ev_on_device = (flags & KANGD3_DEV_EV_ON_DEVICE) != 0;
        io.d_atom_energy = d_atom_energy;
        io.d_atom_virial = d_atom_virial;
        io.vatom_stride_atom = vatom_stride_atom;
        io.vatom_stride_comp = vatom_stride_comp;
        io.sync_check = (flags & KANGD3_DEV_SYNC_CHECK) != 0;
        io.stream = static_cast<cudaStream_t>(cuda_stream);
        g.compute_device(n, io, lattice, origin, pbc);
#endif
    });
}

int kangd3_threads_per_atom(const kangd3_calc *c) { return c ? c->eng.tpa_used : 0; }

int kangd3_tuning(const kangd3_calc *c) { return (c && c->eng.tuning()) ? 1 : 0; }

double kangd3_cell_width(const kangd3_calc *c) { return c ? c->eng.tuned_cell_width_ang() : 0.0; }

int kangd3_prune(const kangd3_calc *c) { return c ? c->eng.tuned_prune() : 0; }

int kangd3_vdw_cap(const kangd3_calc *c) { return c ? c->eng.tuned_vdw_cap() : 1; }

int kangd3_unique_elements(const kangd3_calc *c) { return c ? c->eng.nunique_elements() : 0; }

long kangd3_offsets_gen(const kangd3_calc *c) { return c ? c->eng.offsets_gen() : 0; }

double kangd3_timing_atm(const kangd3_calc *c) { return c ? c->eng.t_atm : 0.0; }

long kangd3_timing(const kangd3_calc *c, double *t7) {
    if (!c) return 0;
    if (t7)
        for (int k = 0; k < 7; k++) t7[k] = c->eng.t[k];
    return c->eng.ncalls;
}

}    // extern "C"
