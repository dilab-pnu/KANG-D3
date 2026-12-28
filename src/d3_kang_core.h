/* ----------------------------------------------------------------------
   d3_kang_core.h -- DFT-D3 (two-body) with a cell list, O(N) memory.
   GNU General Public License version 2 (see LICENSE). Author: Huiyeol Lee, polar2251@pusan.ac.kr
   Part of KANG-D3 (https://github.com/dilab-pnu/KANG-D3).

   This header does not depend on LAMMPS. It holds
     1) parameter loading (element tables, C6 reference table, damping),
     2) the host-side cell list builder,
     3) the per-atom worker functions (one atom = one GPU thread).

   The worker functions compile both as CUDA device code (nvcc) and as
   plain C++ (g++), so the same lines run in the GPU pair style
   (pair_d3_kang.cu) and in the CPU test (test/test_cpu.cpp).

   Physics, constants and parameter tables follow Grimme's DFT-D3 as
   implemented in SevenNet's pair_d3.cu (commit 8207c8a):
     S. Grimme, J. Antony, S. Ehrlich, H. Krieg, J. Chem. Phys. 132, 154104 (2010)
     S. Grimme, S. Ehrlich, L. Goerigk, J. Comput. Chem. 32, 1456 (2011)

   Internal units: Bohr and Hartree.
------------------------------------------------------------------------- */

#ifndef KANGD3_CORE_H
#define KANGD3_CORE_H

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "d3_kang_elempar.h"
#include "d3_kang_funcpar.h"
#include "d3_kang_funcpar_m.h"

#ifdef __CUDACC__
#define KANGD3_FN __host__ __device__ inline
#else
#define KANGD3_FN inline
#endif

namespace kangd3 {

constexpr int MAXC = 5;                      // max number of CN references per element
constexpr int MAX_ELEM = 94;
constexpr double AU_TO_ANG = 0.52917726;     // same constants as dftd3 / SevenNet
constexpr double AU_TO_EV = 27.21138505;
constexpr double K1 = 16.0;                  // CN counting function steepness
constexpr double K3 = -4.0;                  // C6 interpolation weight exponent

/* DAMP_ZEROM is a damping type of its own. DAMP_BJM only selects the refitted BJ parameter table:
   the damping function is the BJ one, so set_damping() stores it as DAMP_BJ. */
enum { DAMP_ZERO = 0, DAMP_BJ = 1, DAMP_ZEROM = 2, DAMP_BJM = 3 };

/* Bohr radius used to convert the tabulated radii (r0ab, rcov) to Bohr. The
   original dftd3 tables are tied to 0.52917726. test/run_tests.py overrides
   this with the CODATA value only to compare against simple-dftd3, which
   converts its radii with CODATA. Leave it alone for production. */
#ifndef KANGD3_PARAM_AU_TO_ANG
#define KANGD3_PARAM_AU_TO_ANG 0.52917726
#endif

/* ======================================================================
   Part 1: parameters
   ====================================================================== */

struct TypePars {
    int nt = 0;                    // number of atom types
    std::vector<double> rcov;      // [nt]            Bohr
    std::vector<double> r2r4;      // [nt]
    std::vector<double> r0ab;      // [nt*nt]         Bohr
    std::vector<double> r0c;       // [nt*nt]         cbrt(r0ab) (Bohr^(1/3))
    std::vector<double> c6ref;     // [nt*nt*MAXC*MAXC]  C6 reference values (a.u.)
    std::vector<double> cnref;     // [nt*MAXC]       reference CN of each element reference
    std::vector<int> mxc;          // [nt]            number of references of each element
};

struct Damping {
    int type = DAMP_BJ;
    double s6 = 1.0, s8 = 0.0, a1 = 0.0, a2 = 0.0, alp6 = 14.0, alp8 = 16.0;
    double beta = 0.0;             // zerom only: shift of the damping argument, in units of R0
};

inline int atomic_number(const std::string &symbol) {
    for (int z = 0; z < MAX_ELEM; z++)
        if (symbol == ELEMENT_SYMBOL[z]) return z + 1;
    return -1;
}

// Z: atomic number of each atom type. The big tables live in d3_kang_pars.h
// (generated from dftd3-lib by tools/gen_pars.py), which must be included by the
// translation unit before this header (it defines KANGD3_R0AB_TABLE and KANGD3_C6AB_TABLE).
#if defined(KANGD3_R0AB_TABLE) && defined(KANGD3_C6AB_TABLE)
inline void load_type_pars(const std::vector<int> &Z, TypePars &tp) {
    static const double r0ab_table[MAX_ELEM][MAX_ELEM] = KANGD3_R0AB_TABLE;
    static const double c6ab_table[32385][5] = KANGD3_C6AB_TABLE;

    if (Z.empty()) throw std::runtime_error("no elements given");
    if (Z.size() > static_cast<size_t>(INT_MAX)) throw std::runtime_error("too many element types");
    const size_t nts = Z.size();
    for (size_t i = 0; i < nts; i++) {
        if (Z[i] < 1 || Z[i] > MAX_ELEM)
            throw std::runtime_error("atomic number " + std::to_string(Z[i]) + " not supported (1-94)");
    }
    if (nts > std::numeric_limits<size_t>::max() / (MAXC * MAXC) / nts)
        throw std::runtime_error("type table size overflow");

    TypePars out;
    out.nt = static_cast<int>(nts);
    out.rcov.assign(nts, 0.0);
    out.r2r4.assign(nts, 0.0);
    out.r0ab.assign(nts * nts, 0.0);
    out.r0c.assign(nts * nts, 0.0);
    out.c6ref.assign(nts * nts * MAXC * MAXC, -1.0);
    out.cnref.assign(nts * MAXC, 0.0);
    out.mxc.assign(nts, 0);

    for (size_t i = 0; i < nts; i++) {
        out.rcov[i] = RCOV_REF[Z[i] - 1] * (AU_TO_ANG / KANGD3_PARAM_AU_TO_ANG);
        out.r2r4[i] = R2R4_REF[Z[i] - 1];
        for (size_t j = 0; j < nts; j++) {
            out.r0ab[i * nts + j] = r0ab_table[Z[i] - 1][Z[j] - 1] / KANGD3_PARAM_AU_TO_ANG;
            out.r0c[i * nts + j] = std::cbrt(out.r0ab[i * nts + j]);
        }
    }

    // Each row: C6ref, Z1 + 100*(ref1-1), Z2 + 100*(ref2-1), CNref1, CNref2
    for (int row = 0; row < 32385; row++) {
        const int code1 = static_cast<int>(c6ab_table[row][1]);
        const int code2 = static_cast<int>(c6ab_table[row][2]);
        const int z1 = (code1 - 1) % 100 + 1, a = (code1 - 1) / 100;
        const int z2 = (code2 - 1) % 100 + 1, b = (code2 - 1) / 100;
        for (size_t i = 0; i < nts; i++) {
            if (Z[i] != z1) continue;
            for (size_t j = 0; j < nts; j++) {
                if (Z[j] != z2) continue;
                out.mxc[i] = std::max(out.mxc[i], a + 1);
                out.mxc[j] = std::max(out.mxc[j], b + 1);
                out.c6ref[((i * nts + j) * MAXC + a) * MAXC + b] = c6ab_table[row][0];
                out.c6ref[((j * nts + i) * MAXC + b) * MAXC + a] = c6ab_table[row][0];
                out.cnref[i * MAXC + a] = c6ab_table[row][3];
                out.cnref[j * MAXC + b] = c6ab_table[row][4];
            }
        }
    }
    tp = std::move(out);
}
#endif

// Returns false if the functional name is unknown for this damping.
inline bool set_damping(int damping, const std::string &functional, Damping &d) {
    const FuncPar *tab = nullptr;
    int ntab = 0;
#define KANGD3_TAB(T) tab = T; ntab = static_cast<int>(sizeof(T) / sizeof(FuncPar))
    switch (damping) {
    case DAMP_ZERO:  KANGD3_TAB(FUNCPAR_ZERO);  break;
    case DAMP_BJ:    KANGD3_TAB(FUNCPAR_BJ);    break;
    case DAMP_ZEROM: KANGD3_TAB(FUNCPAR_ZEROM); break;
    case DAMP_BJM:   KANGD3_TAB(FUNCPAR_BJM);   break;
    default: return false;
    }
#undef KANGD3_TAB
    for (int i = 0; i < ntab; i++) {
        if (functional == tab[i].name) {
            d.type = (damping == DAMP_BJM) ? DAMP_BJ : damping;
            d.s6 = tab[i].s6;
            d.s8 = tab[i].s18;
            d.a1 = tab[i].rs6;       // zero, zerom: rs6;  BJ, bjm: a1
            if (damping == DAMP_ZEROM) {
                d.a2 = 1.0;          // rs8
                d.beta = tab[i].rs18;
            } else {
                d.a2 = tab[i].rs18;  // zero: rs8,  BJ, bjm: a2 (Bohr)
                d.beta = 0.0;
            }
            d.alp6 = 14.0;
            d.alp8 = 16.0;
            return true;
        }
    }
    return false;
}

/* ======================================================================
   Part 2: host-side cell list
   ====================================================================== */

inline void compute_lattice_metric(const double lat[9], double inv_out[9], double h_out[3]) {
    const double *a = lat, *b = lat + 3, *c = lat + 6;
    auto cross3 = [](const double *u, const double *v, double *r) {
        r[0] = u[1] * v[2] - u[2] * v[1];
        r[1] = u[2] * v[0] - u[0] * v[2];
        r[2] = u[0] * v[1] - u[1] * v[0];
    };
    auto norm3 = [](const double *u) { return std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]); };
    double bc[3], ca[3], ab[3];
    cross3(b, c, bc); cross3(c, a, ca); cross3(a, b, ab);
    const double vol = a[0] * bc[0] + a[1] * bc[1] + a[2] * bc[2];
    const double nbc = norm3(bc), nca = norm3(ca), nab = norm3(ab);
    if (!std::isfinite(vol) || std::fabs(vol) <= 1.0e-12 || !(nbc > 0.0) || !(nca > 0.0) || !(nab > 0.0))
        throw std::runtime_error("degenerate or non-finite lattice");
    for (int k = 0; k < 3; k++) {
        inv_out[k] = bc[k] / vol;
        inv_out[3 + k] = ca[k] / vol;
        inv_out[6 + k] = ab[k] / vol;
    }
    h_out[0] = std::fabs(vol) / nbc;
    h_out[1] = std::fabs(vol) / nca;
    h_out[2] = std::fabs(vol) / nab;
}

inline void cell_xrel_bounds(const double cellvec[9], double blo[3], double bhi[3]) {
    constexpr double slack = 1.0e-6;
    for (int c = 0; c < 3; c++) {
        double lo = 0.0, hi = 0.0;
        for (int d = 0; d < 3; d++) {
            const double v = cellvec[3 * d + c];
            if (v < 0.0) lo += v;
            else hi += v;
        }
        blo[c] = lo - slack;
        bhi[c] = hi + slack;
    }
}

struct NonPeriodicCache {
    bool valid = false;
    int periodic[3] = {1, 1, 1};
    double cell_width = 0.0;
    double e[9] = {0};      // unit lattice directions per non-periodic axis
    double e_inv[9] = {0};  // dual basis vectors inv_in[d] * ||lat_in[d]||
    double qlo[3] = {0, 0, 0};
    int nc[3] = {0, 0, 0};
};

inline void quantize_nonperiodic_box(const double lat_in[9], const double orig_in[3], const int periodic[3],
                                     double cell_width, const double fmin[3], const double fmax[3],
                                     NonPeriodicCache &cache, double lat_out[9], double orig_out[3],
                                     int nc_np_out[3]) {
    for (int k = 0; k < 9; k++) lat_out[k] = lat_in[k];
    for (int d = 0; d < 3; d++) { orig_out[d] = orig_in[d]; nc_np_out[d] = 0; }
    if (periodic[0] && periodic[1] && periodic[2]) return;

    double inv_in[9], h_in[3];
    compute_lattice_metric(lat_in, inv_in, h_in);

    double e_cur[9] = {0}, e_inv_cur[9] = {0}, len_cur[3] = {0, 0, 0}, step_cur[3] = {0, 0, 0};
    for (int d = 0; d < 3; d++) {
        if (periodic[d]) continue;
        const double *row = lat_in + 3 * d;
        const double len_d = std::sqrt(row[0] * row[0] + row[1] * row[1] + row[2] * row[2]);
        len_cur[d] = len_d;
        const double h_unit = h_in[d] / len_d;
        step_cur[d] = cell_width / h_unit;
        for (int k = 0; k < 3; k++) {
            e_cur[3 * d + k] = row[k] / len_d;
            e_inv_cur[3 * d + k] = inv_in[3 * d + k] * len_d;
        }
    }

    bool key_ok = cache.valid &&
                  cache.periodic[0] == periodic[0] && cache.periodic[1] == periodic[1] && cache.periodic[2] == periodic[2] &&
                  std::fabs(cache.cell_width - cell_width) <= 1.0e-12 * std::max(1.0, cell_width);
    if (key_ok) {
        for (int d = 0; d < 3 && key_ok; d++) {
            if (periodic[d]) continue;
            for (int k = 0; k < 3; k++) {
                if (std::fabs(cache.e[3 * d + k] - e_cur[3 * d + k]) > 1.0e-12 ||
                    std::fabs(cache.e_inv[3 * d + k] - e_inv_cur[3 * d + k]) > 1.0e-12 * std::max(1.0, std::fabs(e_inv_cur[3 * d + k]))) {
                    key_ok = false;
                    break;
                }
            }
        }
    }

    for (int d = 0; d < 3; d++) {
        if (periodic[d]) continue;
        const double *ed = e_cur + 3 * d;
        const double *einv = e_inv_cur + 3 * d;
        const double len_d = len_cur[d];
        const double step_d = step_cur[d];
        const double q_orig = orig_in[0] * einv[0] + orig_in[1] * einv[1] + orig_in[2] * einv[2];
        const double q_min = q_orig + fmin[d] * len_d;
        const double q_max = q_orig + fmax[d] * len_d;
        if (!std::isfinite(q_min) || !std::isfinite(q_max))
            throw std::runtime_error("non-finite atom coordinate");
        const double span = std::max(0.0, q_max - q_min);
        const double pad = std::max(1.0 / AU_TO_ANG, 0.25 * step_d);
        double nc_f = std::ceil((span + 2.0 * pad) / step_d);
        if (!std::isfinite(nc_f) || nc_f < 1.0) nc_f = 1.0;
        const int nc_req = static_cast<int>(std::min(nc_f, 1.0e9));

        double qlo = 0.0;
        int nc_use = nc_req;
        const bool reuse_axis = key_ok && cache.nc[d] >= 1 &&
                                q_min >= cache.qlo[d] + 1.0e-9 &&
                                q_max <= cache.qlo[d] + static_cast<double>(cache.nc[d]) * step_d - 1.0e-9 &&
                                cache.nc[d] <= nc_req + 2;
        if (reuse_axis) {
            qlo = cache.qlo[d];
            nc_use = cache.nc[d];
        } else {
            const double mid = 0.5 * (q_min + q_max);
            qlo = mid - 0.5 * (static_cast<double>(nc_use) * step_d);
            cache.qlo[d] = qlo;
            cache.nc[d] = nc_use;
        }

        const double d_shift = qlo - q_orig;
        const double box_len = static_cast<double>(nc_use) * step_d;
        for (int k = 0; k < 3; k++) {
            orig_out[k] += d_shift * ed[k];
            lat_out[3 * d + k] = box_len * ed[k];
            cache.e[3 * d + k] = ed[k];
            cache.e_inv[3 * d + k] = einv[k];
        }
        nc_np_out[d] = nc_use;
    }
    cache.valid = true;
    cache.cell_width = cell_width;
    for (int d = 0; d < 3; d++) cache.periodic[d] = periodic[d];
}

struct CellGrid {
    int n = 0;
    int nc[3] = {1, 1, 1};
    int periodic[3] = {1, 1, 1};
    double lat[9] = {0};                 // rows a, b, c (Bohr)
    double cellvec[9] = {0};             // rows a/nc0, b/nc1, c/nc2 (Bohr)

    // atoms sorted by cell
    std::vector<int> order;              // order[sorted index] = original index
    std::vector<int> type;               // [n]   0-based type, sorted
    std::vector<int> cxyz;               // [3n]  cell coordinates, sorted
    std::vector<double> xrel;            // [3n]  position relative to its cell origin (Bohr), sorted
    std::vector<int> cell_start;         // [ncell + 1]
    double xrel_lo[3] = {0, 0, 0}, xrel_hi[3] = {0, 0, 0};   // range of xrel over all atoms (Bohr)

    // The cell offsets depend only on the cell vectors, the grid, the periodicity and the cutoffs.
    // With a fixed box they are built once; offsets_gen counts how often they changed.
    bool reuse_offsets = true;
    long offsets_gen = 0;
    std::vector<double> offsets_key;
    NonPeriodicCache np_cache;
    void reset_nonperiodic_cache() { np_cache = NonPeriodicCache{}; }

    // scratch arrays of build(), kept between calls so that a step does not allocate
    std::vector<int> cid_, cxyz_u_, fill_;
    std::vector<double> xrel_u_;

    // neighbor cell offsets for each cutoff: integer offset and its displacement vector
    std::vector<int> offk_cn, offk_vdw;      // [3 * noff]
    std::vector<double> offd_cn, offd_vdw;   // [3 * noff]  Bohr

    int ncell() const { return nc[0] * nc[1] * nc[2]; }

    /* x_ang: positions [3n] in Angstrom, type0: 0-based types [n],
       lat_ang: lattice rows a, b, c in Angstrom, origin_ang: box origin,
       rthr / cnthr: squared cutoffs in Bohr^2, cell_width: target cell width in Bohr */
    void build(int natoms, const double *x_ang, const int *type0,
               const double *lat_ang, const double *origin_ang, const int *periodic_in,
               double rthr, double cnthr, double cell_width,
               const int *type_map = nullptr, int type_map_size = 0) {
        if (natoms < 0 || static_cast<long long>(natoms) * MAXC > INT_MAX)
            throw std::runtime_error("atom count out of range");
        if (!std::isfinite(rthr) || !std::isfinite(cnthr) || !(rthr > 0.0) || !(cnthr > 0.0) ||
            !std::isfinite(cell_width) || !(cell_width > 0.0))
            throw std::runtime_error("cutoffs and cell width must be finite and positive");
        n = natoms;
        double orig[3];
        for (int d = 0; d < 3; d++) {
            periodic[d] = periodic_in[d];
            if (!std::isfinite(origin_ang[d])) throw std::runtime_error("non-finite box origin");
            orig[d] = origin_ang[d] / AU_TO_ANG;
        }
        for (int k = 0; k < 9; k++) {
            if (!std::isfinite(lat_ang[k])) throw std::runtime_error("non-finite lattice vector");
            lat[k] = lat_ang[k] / AU_TO_ANG;
        }

        // inverse lattice (frac_d = (x - orig) . inv[d]) and perpendicular heights h[3]
        double inv[9], h[3];
        compute_lattice_metric(lat, inv, h);

        int nc_np[3] = {0, 0, 0};
        if (n > 0 && (!periodic[0] || !periodic[1] || !periodic[2])) {
            /* Non-periodic directions: shrink/quantize each non-periodic axis to an integer
               multiple of cell_width with hysteresis padding so empty vacuum cells disappear
               and offsets_key stays stable across MD steps. */
            double fmin[3] = {1.0e300, 1.0e300, 1.0e300}, fmax[3] = {-1.0e300, -1.0e300, -1.0e300};
            for (int i = 0; i < n; i++) {
                const size_t base = 3 * static_cast<size_t>(i);
                const double rx = (x_ang[base] - origin_ang[0]) / AU_TO_ANG;
                const double ry = (x_ang[base + 1] - origin_ang[1]) / AU_TO_ANG;
                const double rz = (x_ang[base + 2] - origin_ang[2]) / AU_TO_ANG;
                for (int d = 0; d < 3; d++) {
                    if (periodic[d]) continue;
                    const double s = rx * inv[3 * d] + ry * inv[3 * d + 1] + rz * inv[3 * d + 2];
                    if (!std::isfinite(s)) throw std::runtime_error("non-finite atom coordinate");
                    if (s < fmin[d]) fmin[d] = s;
                    if (s > fmax[d]) fmax[d] = s;
                }
            }
            double lat_in[9], orig_in[3];
            for (int k = 0; k < 9; k++) lat_in[k] = lat[k];
            for (int d = 0; d < 3; d++) orig_in[d] = orig[d];
            quantize_nonperiodic_box(lat_in, orig_in, periodic, cell_width, fmin, fmax, np_cache, lat, orig, nc_np);
            compute_lattice_metric(lat, inv, h);
        }

        for (int d = 0; d < 3; d++) {
            if (!periodic[d] && n > 0 && nc_np[d] > 0) {
                nc[d] = nc_np[d];
            } else {
                const double q = std::floor(h[d] / cell_width);
                nc[d] = (q >= 1.0) ? static_cast<int>(std::min(q, 1.0e9)) : 1;
            }
        }
        while (static_cast<double>(nc[0]) * nc[1] * nc[2] > 16.0e6) {      // keep the cell table small
            int dmax = 0;
            for (int d = 1; d < 3; d++) if (nc[d] > nc[dmax]) dmax = d;
            nc[dmax] = (nc[dmax] + 1) / 2;
        }
        for (int d = 0; d < 3; d++)
            for (int k = 0; k < 3; k++) cellvec[3 * d + k] = lat[3 * d + k] / nc[d];

        // bin atoms
        const int ncells = ncell();
        cid_.resize(n);
        cxyz_u_.resize(3 * static_cast<size_t>(n));
        xrel_u_.resize(3 * static_cast<size_t>(n));
        std::vector<int> &cid = cid_;
        std::vector<int> &cxyz_unsorted = cxyz_u_;
        std::vector<double> &xrel_unsorted = xrel_u_;
        cell_start.assign(ncells + 1, 0);
        for (int k = 0; k < 3; k++) { xrel_lo[k] = 1.0e300; xrel_hi[k] = -1.0e300; }
        const double orig_ang_eff[3] = {orig[0] * AU_TO_ANG, orig[1] * AU_TO_ANG, orig[2] * AU_TO_ANG};
        for (int i = 0; i < n; i++) {
            const size_t base = 3 * static_cast<size_t>(i);
            const double rx = (x_ang[base] - orig_ang_eff[0]) / AU_TO_ANG;
            const double ry = (x_ang[base + 1] - orig_ang_eff[1]) / AU_TO_ANG;
            const double rz = (x_ang[base + 2] - orig_ang_eff[2]) / AU_TO_ANG;
            double u[3];
            int ci[3];
            for (int d = 0; d < 3; d++) {
                double s = rx * inv[3 * d] + ry * inv[3 * d + 1] + rz * inv[3 * d + 2];
                if (!std::isfinite(s)) throw std::runtime_error("non-finite atom coordinate");
                if (periodic[d]) s -= std::floor(s);
                const double sc = s * nc[d];
                ci[d] = std::min(nc[d] - 1, std::max(0, static_cast<int>(std::floor(sc))));
                u[d] = sc - ci[d];
            }
            cid[i] = (ci[0] * nc[1] + ci[1]) * nc[2] + ci[2];
            cell_start[cid[i] + 1]++;
            for (int k = 0; k < 3; k++) {
                const double xv = u[0] * cellvec[k] + u[1] * cellvec[3 + k] + u[2] * cellvec[6 + k];
                cxyz_unsorted[base + k] = ci[k];
                xrel_unsorted[base + k] = xv;
                if (xv < xrel_lo[k]) xrel_lo[k] = xv;
                if (xv > xrel_hi[k]) xrel_hi[k] = xv;
            }
        }
        for (int cidx = 0; cidx < ncells; cidx++) cell_start[cidx + 1] += cell_start[cidx];

        // counting sort
        order.resize(n);
        type.resize(n);
        cxyz.resize(3 * static_cast<size_t>(n));
        xrel.resize(3 * static_cast<size_t>(n));
        fill_.assign(cell_start.begin(), cell_start.end() - 1);
        std::vector<int> &fill = fill_;
        for (int i = 0; i < n; i++) {
            const int s = fill[cid[i]]++;
            order[s] = i;
            int mapped_t = type0[i];
            if (type_map) {
                if (mapped_t < 0 || mapped_t >= type_map_size)
                    throw std::runtime_error("atom type out of range");
                mapped_t = type_map[mapped_t];
            }
            type[s] = mapped_t;
            const size_t sb = 3 * static_cast<size_t>(s);
            const size_t ib = 3 * static_cast<size_t>(i);
            for (int k = 0; k < 3; k++) {
                cxyz[sb + k] = cxyz_unsorted[ib + k];
                xrel[sb + k] = xrel_unsorted[ib + k];
            }
        }

        update_offsets_from_metric(lat, nc, periodic, h, rthr, cnthr);
    }

    // Shared by CPU CellGrid::build and GPU CellGridGPU: updates cellvec/nc/periodic/offsets_key/offk/offd in place.
    void update_offsets_from_metric(const double lat_bohr[9], const int nc_in[3], const int periodic_in[3],
                                    const double h_in[3], double rthr, double cnthr) {
        for (int k = 0; k < 9; k++) lat[k] = lat_bohr[k];
        for (int d = 0; d < 3; d++) {
            nc[d] = nc_in[d];
            periodic[d] = periodic_in[d];
            for (int k = 0; k < 3; k++) cellvec[3 * d + k] = lat_bohr[3 * d + k] / nc_in[d];
        }
        std::vector<double> key(cellvec, cellvec + 9);
        for (int d = 0; d < 3; d++) { key.push_back(nc[d]); key.push_back(periodic[d]); }
        key.push_back(rthr); key.push_back(cnthr);
        if (!reuse_offsets || key != offsets_key) {
            const double w[3] = {h_in[0] / nc[0], h_in[1] / nc[1], h_in[2] / nc[2]};
            std::vector<int> k_cn, k_vdw;
            std::vector<double> d_cn, d_vdw;
            build_offsets(std::sqrt(cnthr), w, k_cn, d_cn);
            build_offsets(std::sqrt(rthr), w, k_vdw, d_vdw);
            offk_cn.swap(k_cn);
            offd_cn.swap(d_cn);
            offk_vdw.swap(k_vdw);
            offd_vdw.swap(d_vdw);
            offsets_key.swap(key);
            offsets_gen++;
        }
    }

  private:
    static void cross(const double *u, const double *v, double *r) {
        r[0] = u[1] * v[2] - u[2] * v[1];
        r[1] = u[2] * v[0] - u[0] * v[2];
        r[2] = u[0] * v[1] - u[1] * v[0];
    }
    static double norm(const double *u) { return std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]); }

    /* All integer cell offsets k for which two atoms, one in cell 0 and one in
       cell k, can be closer than rc. The difference vector of such a pair is
       sum_d t_d * cellvec_d with t_d in [k_d - 1, k_d + 1]. A rigorous lower
       bound of its length follows from interval arithmetic on each Cartesian
       component (exact for orthogonal boxes). */
    void build_offsets(double rc, const double *w, std::vector<int> &offk, std::vector<double> &offd) const {
        int m[3];
        double grid_pts = 1.0;
        for (int d = 0; d < 3; d++) {
            double mf = std::floor(rc / w[d]) + 1.0;
            if (!periodic[d]) mf = std::min(mf, static_cast<double>(nc[d] - 1));
            if (!std::isfinite(mf) || mf > 1.0e8)
                throw std::runtime_error("cutoff / cell width ratio too large");
            m[d] = static_cast<int>(mf);
            grid_pts *= (2.0 * mf + 1.0);
        }
        if (!std::isfinite(grid_pts) || grid_pts > 2.0e8)
            throw std::runtime_error("cutoff / cell width ratio produces too many neighbor cell offsets");
        offk.clear();
        offd.clear();
        const double rc2 = rc * rc * (1.0 + 1.0e-10);
        for (int kx = -m[0]; kx <= m[0]; kx++)
            for (int ky = -m[1]; ky <= m[1]; ky++)
                for (int kz = -m[2]; kz <= m[2]; kz++) {
                    const int k[3] = {kx, ky, kz};
                    double bound2 = 0.0;
                    for (int axis = 0; axis < 3; axis++) {
                        double lo = 0.0, hi = 0.0;
                        for (int d = 0; d < 3; d++) {
                            const double v1 = (k[d] - 1) * cellvec[3 * d + axis];
                            const double v2 = (k[d] + 1) * cellvec[3 * d + axis];
                            lo += std::min(v1, v2);
                            hi += std::max(v1, v2);
                        }
                        if (lo > 0.0) bound2 += lo * lo;
                        else if (hi < 0.0) bound2 += hi * hi;
                    }
                    if (bound2 > rc2) continue;
                    for (int d = 0; d < 3; d++) offk.push_back(k[d]);
                    for (int axis = 0; axis < 3; axis++)
                        offd.push_back(kx * cellvec[axis] + ky * cellvec[3 + axis] + kz * cellvec[6 + axis]);
                }
    }
};

/* ======================================================================
   Part 3: per-atom workers (R = float or double)

   View holds plain pointers, so it can be passed by value to a CUDA
   kernel. All per-atom arrays are in cell-sorted order.
   ====================================================================== */

/* Position inside its cell (Bohr) and 0-based type of one atom. One record is read with a single
   wide load; the neighbor loops used to read x, y, z and the type with four separate loads.
   (The alignment is only declared for the GPU compiler; both layouts have the same size.) */
template <typename R>
#ifdef __CUDACC__
struct alignas(4 * sizeof(R)) Pos4 {
#else
struct Pos4 {
#endif
    R x, y, z;
    int t;
};

template <typename R>
struct View {
    int n, nt;
    int nc[3];
    int periodic[3];
    int damping;
    int prune_cn = 0;                  // 1: the CN passes skip cells out of range of atom i (same results)
    R blo[3], bhi[3];              // range of xrel (position inside its cell) over all atoms
    R rthr, cnthr;                 // squared cutoffs (Bohr^2)
    R s6;
    R bz6, bz8;                    // zerom: beta / rs6, beta / rs8 (damping argument r/(rs R0) + beta R0 = r/q + bz q); 0 otherwise
    int atm = 0;                   // 1: add the three-body (ATM) term (needs rthr3 <= cnthr)
    R rthr3 = 0, s9 = 1;           // ATM: squared cutoff (Bohr^2), prefactor
    const R *r0ab = nullptr;       // [nt*nt]   ATM damping radii (Bohr)
    const R *r0c = nullptr;        // [nt*nt]   cbrt(r0ab) (Bohr^(1/3))

    const Pos4<R> *pos;            // [n]       position in its cell and type, cell-sorted
    const int *cxyz;               // [3n]
    const int *cell_start;         // [ncell + 1]

    int noff_cn, noff_vdw;
    const int *offk_cn;            // [3 noff_cn]
    const R *offd_cn;              // [3 noff_cn]
    const int *offk_vdw;
    const R *offd_vdw;

    const R *rcov;                 // [nt]
    const R *pairpar;              // [nt*nt*3] damping constants per type pair (see make_pairpar)
    const double *c6ref;           // [nt*nt*MAXC*MAXC]
    const double *cnref;           // [nt*MAXC]
    const int *mxc;                // [nt]

    R *cn;                         // [n]       coordination number
    R *p;                          // [n*MAXC]  normalised C6 interpolation weights
    R *dp;                         // [n*MAXC]  d p / d CN
    R *G;                          // [n*nt*MAXC]  G[j][t][a] = sum_b c6ref[t][type_j][a][b] p_b(j)
    R *dc6i;                       // [n]       dE/dCN
    double *f;                     // [3n]      force (Hartree/Bohr)
    double *ev;                    // [7n]      energy, virial xx yy zz xy xz yz (Hartree); nullptr = forces only
};

/* damping constants per type pair, computed once on the host in double:
     zero, zerom: [0] = rs6 * r0ab, [1] = rs8 * r0ab, [2] = s8 * r2r4_i * r2r4_j
     BJ  : [0] = R0^6,       [1] = R0^8,       [2] = s8 * 3 * r2r4_i * r2r4_j
           with R0 = a1 * sqrt(3 * r2r4_i * r2r4_j) + a2 */
inline void make_pairpar(const TypePars &tp, const Damping &d, std::vector<double> &pairpar) {
    const size_t nts = static_cast<size_t>(tp.nt);
    pairpar.assign(nts * nts * 3, 0.0);
    for (size_t i = 0; i < nts; i++)
        for (size_t j = 0; j < nts; j++) {
            double *q = &pairpar[(i * nts + j) * 3];
            if (d.type == DAMP_ZERO || d.type == DAMP_ZEROM) {
                q[0] = d.a1 * tp.r0ab[i * nts + j];
                q[1] = d.a2 * tp.r0ab[i * nts + j];
                q[2] = d.s8 * tp.r2r4[i] * tp.r2r4[j];
            } else {
                const double r42x3 = 3.0 * tp.r2r4[i] * tp.r2r4[j];
                const double R0 = d.a1 * std::sqrt(r42x3) + d.a2;
                const double R0_2 = R0 * R0;
                q[0] = R0_2 * R0_2 * R0_2;
                q[1] = q[0] * R0_2;
                q[2] = d.s8 * r42x3;
            }
        }
}

KANGD3_FN float d3_exp(float x) { return expf(x); }
KANGD3_FN double d3_exp(double x) { return exp(x); }
KANGD3_FN float d3_sqrt(float x) { return sqrtf(x); }
KANGD3_FN double d3_sqrt(double x) { return sqrt(x); }
KANGD3_FN float d3_cbrt(float x) { return cbrtf(x); }
KANGD3_FN double d3_cbrt(double x) { return cbrt(x); }
#ifdef __CUDA_ARCH__
KANGD3_FN float d3_rsqrt(float x) { return rsqrtf(x); }
KANGD3_FN double d3_rsqrt(double x) { return rsqrt(x); }
KANGD3_FN float d3_rcbrt(float x) { return rcbrtf(x); }
KANGD3_FN double d3_rcbrt(double x) { return rcbrt(x); }
#else
KANGD3_FN float d3_rsqrt(float x) { return 1.0f / sqrtf(x); }
KANGD3_FN double d3_rsqrt(double x) { return 1.0 / sqrt(x); }
KANGD3_FN float d3_rcbrt(float x) { return 1.0f / cbrtf(x); }
KANGD3_FN double d3_rcbrt(double x) { return 1.0 / cbrt(x); }
#endif

/* Map (cell of atom) + (offset k) to the index of the neighbor cell.
   Periodic directions wrap; the displacement already carries the unwrapped
   offset, so no image shift is needed. Returns false if the cell lies
   outside a non-periodic box. */
template <typename R>
KANGD3_FN bool neighbor_cell(const View<R> &v, const int *ci, const int *k, int &cell) {
    int w[3];
    for (int d = 0; d < 3; d++) {
        int t = ci[d] + k[d];
        const int ncd = v.nc[d];
        if (t < 0 || t >= ncd) {
            if (!v.periodic[d]) return false;
            const int q = (t >= 0) ? t / ncd : -((ncd - 1 - t) / ncd);
            t -= q * ncd;
        }
        w[d] = t;
    }
    cell = (w[0] * v.nc[1] + w[1]) * v.nc[2] + w[2];
    return true;
}

/* Per-atom pruning: (sx, sy, sz) is the origin of a neighbor cell relative to atom i, and
   every atom j of that cell sits at xrel_j in [blo, bhi], so each component of r_ij lies in
   [s + blo, s + bhi]. If the closest point of that box is beyond the cutoff, no atom of the
   cell can be in range. Only pairs that the r2 test would reject anyway are skipped, so the
   results do not change. Used by pass 3 only (VDW_OPT_PRUNE). The 1e-4 margin covers rounding in single precision. */
template <typename R>
KANGD3_FN bool cell_out_of_range(const View<R> &v, R sx, R sy, R sz, R rc2) {
    const R s[3] = {sx, sy, sz};
    R b = 0;
    for (int c = 0; c < 3; c++) {
        const R lo = s[c] + v.blo[c], hi = s[c] + v.bhi[c];
        if (lo > 0) b += lo * lo;
        else if (hi < 0) b += hi * hi;
    }
    return b > rc2 * static_cast<R>(1.0001);
}

/* ---- pass 1: coordination number of atom i ---- */
/* Each pass is split into  partial(v, i, o0, ostride, acc)  over the cell offsets
   o = o0, o0 + ostride, ...  and a final write. ostride = 1 is the serial version
   (one thread per atom); the "block" GPU kernels give atom i one thread block whose
   threads take every blockDim-th offset and reduce acc in shared memory. */
template <typename R>
KANGD3_FN double cn_partial(const View<R> &v, int i, int o0, int ostride) {
    const Pos4<R> pi = v.pos[i];
    const R rcov_i = v.rcov[pi.t];
    const R xi = pi.x, yi = pi.y, zi = pi.z;
    const R k1 = static_cast<R>(K1), one = static_cast<R>(1.0);
    double cn = 0.0;

    for (int o = o0; o < v.noff_cn; o += ostride) {
        const R sx = v.offd_cn[3 * o] - xi, sy = v.offd_cn[3 * o + 1] - yi, sz = v.offd_cn[3 * o + 2] - zi;
        if (v.prune_cn && cell_out_of_range(v, sx, sy, sz, v.cnthr)) continue;
        const int *k = v.offk_cn + 3 * o;
        int cell;
        if (!neighbor_cell(v, v.cxyz + 3 * i, k, cell)) continue;
        const int jbeg = v.cell_start[cell], jend = v.cell_start[cell + 1];
        if (jbeg == jend) continue;
        const bool same_image = (k[0] == 0 && k[1] == 0 && k[2] == 0);

        R part = 0;
        for (int j = jbeg; j < jend; j++) {
            if (same_image && j == i) continue;
            const Pos4<R> pj = v.pos[j];
            const R dx = pj.x + sx, dy = pj.y + sy, dz = pj.z + sz;
            const R r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > v.cnthr) continue;
            const R r_rc = one / d3_sqrt(r2);
            const R rcov_sum = rcov_i + v.rcov[pj.t];
            part += one / (one + d3_exp(-k1 * (rcov_sum * r_rc - one)));
        }
        cn += part;
    }
    return cn;
}

template <typename R>
KANGD3_FN void atom_cn(const View<R> &v, int i) { v.cn[i] = static_cast<R>(cn_partial(v, i, 0, 1)); }

/* ---- pass 2: C6 interpolation weights of atom i (no neighbor loop) ----
   C6_ij = sum_ab c6ref_ab L_ab / sum_ab L_ab with L_ab = exp(K3 [(CN_i - CNref_a)^2 + (CN_j - CNref_b)^2]).
   L_ab factorises into w_a(i) * w_b(j), so with p_a = w_a / sum_a w_a
       C6_ij = sum_a p_a(i) * G[j][type_i][a],   dC6_ij/dCN_i = sum_a dp_a(i) * G[j][type_i][a].
   The exponentials are evaluated in double for every precision setting. */
template <typename R>
KANGD3_FN void atom_weights(const View<R> &v, int i) {
    const int ti = v.pos[i].t;
    const int m = v.mxc[ti];
    const double cn = static_cast<double>(v.cn[i]);

    double w[MAXC], dw[MAXC], p[MAXC], dp[MAXC];
    double sum = 0.0, dsum = 0.0, d2min = 1.0e300;
    int nearest = 0;
    for (int a = 0; a < m; a++) {
        const double d = cn - v.cnref[ti * MAXC + a];
        const double d2 = d * d;
        if (d2 < d2min) { d2min = d2; nearest = a; }
        w[a] = exp(K3 * d2);
        dw[a] = 2.0 * K3 * d * w[a];
        sum += w[a];
        dsum += dw[a];
    }
    for (int a = 0; a < MAXC; a++) { p[a] = 0.0; dp[a] = 0.0; }
    if (sum > 1.0e-99) {
        const double inv = 1.0 / sum;
        for (int a = 0; a < m; a++) {
            p[a] = w[a] * inv;
            dp[a] = (dw[a] - p[a] * dsum) * inv;
        }
    } else {
        p[nearest] = 1.0;        // CN far from every reference: take the nearest one
    }
    for (int a = 0; a < MAXC; a++) {
        v.p[i * MAXC + a] = static_cast<R>(p[a]);
        v.dp[i * MAXC + a] = static_cast<R>(dp[a]);
    }
    for (int t = 0; t < v.nt; t++) {
        const int mt = v.mxc[t];
        const double *c6 = v.c6ref + (static_cast<long long>(t) * v.nt + ti) * MAXC * MAXC;
        for (int a = 0; a < MAXC; a++) {
            double g = 0.0;
            if (a < mt)
                for (int b = 0; b < m; b++) g += c6[a * MAXC + b] * p[b];
            v.G[(static_cast<long long>(i) * v.nt + t) * MAXC + a] = static_cast<R>(g);
        }
    }
}

/* ---- pass 3: two-body energy, force and virial with C6 held fixed; also dE/dCN_i ----
   Every ordered pair (i, j, image) is visited from atom i, so each atom writes
   only its own outputs. Energy and virial get the factor 1/2. */
/* accumulator of pass 3: energy, dE/dCN_i, force (3), virial (6) [or dc6i + force (3) when NOEV] */
constexpr int VDW_NACC = 11;
constexpr int VDW_NACC_NOEV = 4;
/* accumulator of pass 4: force (3), virial (6) [or force (3) when NOEV] */
constexpr int CNF_NACC = 9;
constexpr int CNF_NACC_NOEV = 3;

/* OPT is a compile-time choice (no branch in the loops): bit 0 = BJ pair term without sqrt
   (results change in the last digits), bit 1 = skip neighbor cells out of range of atom i
   (same results). OPT = 0 is the reference path. */
constexpr int VDW_OPT_FAST = 1, VDW_OPT_PRUNE = 2, VDW_OPT_NOEV = 4, VDW_NOPT = 8;   // NOEV: no energy and virial (forces unchanged)

/* Pair term of pass 3 for the pair (i, j) at squared distance r2, with q = pairpar of the two types:
     x1   : the force vector is  -x1 * (dx, dy, dz)  (x1 = (dE/dr) / r with C6 held fixed)
     rest : the pair energy is   -rest * c6, and dE/dC6 = -rest
   One branch per damping function; OPT is a compile-time constant, so the unused branches vanish. */
template <int OPT, typename R>
KANGD3_FN void pair_term(const View<R> &v, const R *q, R c6, R r2, R &x1, R &rest) {
    const R one = static_cast<R>(1.0);
    const R s6 = v.s6;
    if (v.damping == DAMP_ZERO) {
        const R r_rc = one / d3_sqrt(r2);
        const R u6 = q[0] * r_rc;
        R t6 = u6 * u6 * u6;       // ^3
        t6 *= t6;                  // ^6
        t6 *= u6;                  // ^7
        t6 *= t6;                  // ^14
        const R damp6 = one / (one + static_cast<R>(6.0) * t6);
        const R u8 = q[1] * r_rc;
        R t8 = u8 * u8;            // ^2
        t8 *= t8;                  // ^4
        t8 *= t8;                  // ^8
        t8 *= t8;                  // ^16
        const R damp8 = one / (one + static_cast<R>(6.0) * t8);
        const R r2_rc = r_rc * r_rc;
        const R r6_rc = r2_rc * r2_rc * r2_rc;
        const R r8_rc = r6_rc * r2_rc;
        const R s8r42 = q[2];
        // Guard t*damp against (+Inf)*0 = NaN at extreme short range in fp32 (BJ path is unaffected).
        const R t6d6 = (damp6 == static_cast<R>(0)) ? static_cast<R>(0) : (t6 * damp6);
        const R t8d8 = (damp8 == static_cast<R>(0)) ? static_cast<R>(0) : (t8 * damp8);
        x1 = static_cast<R>(6.0) * c6 * r8_rc *
             (s6 * damp6 * (static_cast<R>(14.0) * t6d6 - one) +
              r2_rc * s8r42 * damp8 * (static_cast<R>(48.0) * t8d8 - static_cast<R>(4.0)));
        rest = r6_rc * (s6 * damp6 + static_cast<R>(3.0) * r2_rc * s8r42 * damp8);
    } else if (v.damping == DAMP_ZEROM) {
        /* modified zero damping: f_n = 1 / (1 + 6 w^-alpha_n), w = r / (rs_n R0) + beta R0.
           With k = (r/A) / w the force term is the zero-damping one with alpha t f -> alpha k t f
           (k = 1 for beta = 0). */
        const R r = d3_sqrt(r2);
        const R r_rc = one / r;
        const R a6 = r / q[0], a8 = r / q[1];
        const R i6 = one / (a6 + v.bz6 * q[0]);
        const R i8 = one / (a8 + v.bz8 * q[1]);
        const R p2 = i6 * i6, p4 = p2 * p2, p8 = p4 * p4;
        const R t6 = p8 * p4 * p2;                 // w6^-14
        const R damp6 = one / (one + static_cast<R>(6.0) * t6);
        const R o2 = i8 * i8, o4 = o2 * o2, o8 = o4 * o4;
        const R t8 = o8 * o8;                      // w8^-16
        const R damp8 = one / (one + static_cast<R>(6.0) * t8);
        const R k6 = a6 * i6, k8 = a8 * i8;
        const R r2_rc = r_rc * r_rc;
        const R r6_rc = r2_rc * r2_rc * r2_rc;
        const R r8_rc = r6_rc * r2_rc;
        const R s8r42 = q[2];
        const R t6d6 = (damp6 == static_cast<R>(0)) ? static_cast<R>(0) : (t6 * damp6);
        const R t8d8 = (damp8 == static_cast<R>(0)) ? static_cast<R>(0) : (t8 * damp8);
        x1 = static_cast<R>(6.0) * c6 * r8_rc *
             (s6 * damp6 * (static_cast<R>(14.0) * k6 * t6d6 - one) +
              r2_rc * s8r42 * damp8 * (static_cast<R>(48.0) * k8 * t8d8 - static_cast<R>(4.0)));
        rest = r6_rc * (s6 * damp6 + static_cast<R>(3.0) * r2_rc * s8r42 * damp8);
    } else if (OPT & VDW_OPT_FAST) {
        // same formulas as below written in powers of r^2: no sqrt, one division
        const R r4 = r2 * r2;
        const R r6 = r4 * r2;
        const R d6 = r6 + q[0], d8 = r4 * r4 + q[1];
        const R inv = one / (d6 * d8);
        const R t6 = inv * d8, t8 = inv * d6;
        const R s8r42x3 = q[2];
        x1 = -c6 * (static_cast<R>(6.0) * s6 * r4 * t6 * t6 +
                    static_cast<R>(8.0) * s8r42x3 * r6 * t8 * t8);
        rest = s6 * t6 + s8r42x3 * t8;
    } else {
        const R r = d3_sqrt(r2);
        const R r5 = r2 * r2 * r;
        const R r7 = r5 * r2;
        const R t6 = one / (r5 * r + q[0]);
        const R t8 = one / (r7 * r + q[1]);
        const R s8r42x3 = q[2];
        x1 = -c6 * (static_cast<R>(6.0) * s6 * r5 * t6 * t6 +
                    static_cast<R>(8.0) * s8r42x3 * r7 * t8 * t8) / r;
        rest = s6 * t6 + s8r42x3 * t8;
    }
}

template <int OPT, typename R>
KANGD3_FN void vdw_partial(const View<R> &v, int i, int o0, int ostride, double *acc) {
    const Pos4<R> posi = v.pos[i];
    const int ti = posi.t;
    const int m = v.mxc[ti];
    const R xi = posi.x, yi = posi.y, zi = posi.z;
    R pi[MAXC], dpi[MAXC];
    for (int a = 0; a < MAXC; a++) { pi[a] = v.p[i * MAXC + a]; dpi[a] = v.dp[i * MAXC + a]; }

    double e = 0.0, dc6i = 0.0;
    double f[3] = {0.0, 0.0, 0.0};
    double s[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    for (int o = o0; o < v.noff_vdw; o += ostride) {
        const R sx = v.offd_vdw[3 * o] - xi, sy = v.offd_vdw[3 * o + 1] - yi, sz = v.offd_vdw[3 * o + 2] - zi;
        if ((OPT & VDW_OPT_PRUNE) && cell_out_of_range(v, sx, sy, sz, v.rthr)) continue;    // before any cell table access
        const int *k = v.offk_vdw + 3 * o;
        int cell;
        if (!neighbor_cell(v, v.cxyz + 3 * i, k, cell)) continue;
        const int jbeg = v.cell_start[cell], jend = v.cell_start[cell + 1];
        if (jbeg == jend) continue;
        const bool same_image = (k[0] == 0 && k[1] == 0 && k[2] == 0);

        R pe = 0, pd = 0, pfx = 0, pfy = 0, pfz = 0;
        R ps0 = 0, ps1 = 0, ps2 = 0, ps3 = 0, ps4 = 0, ps5 = 0;
        for (int j = jbeg; j < jend; j++) {
            if (same_image && j == i) continue;
            const Pos4<R> pj = v.pos[j];
            const R dx = pj.x + sx, dy = pj.y + sy, dz = pj.z + sz;
            const R r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > v.rthr) continue;

            const R *g = v.G + (static_cast<long long>(j) * v.nt + ti) * MAXC;
            R c6 = 0, dc6 = 0;
            for (int a = 0; a < m; a++) { c6 += pi[a] * g[a]; dc6 += dpi[a] * g[a]; }

            const R *q = v.pairpar + (ti * v.nt + pj.t) * 3;
            R x1, rest;      // force vector = -x1 * (dx,dy,dz);  pair energy = -rest * c6
            pair_term<OPT>(v, q, c6, r2, x1, rest);

            if (!(OPT & VDW_OPT_NOEV)) pe -= rest * c6;
            pd += rest * dc6;
            const R vx = x1 * dx, vy = x1 * dy, vz = x1 * dz;
            if (j != i) { pfx -= vx; pfy -= vy; pfz -= vz; }   // an atom feels no force from its own images
            if (!(OPT & VDW_OPT_NOEV)) {
                ps0 += vx * dx; ps1 += vy * dy; ps2 += vz * dz;
                ps3 += vx * dy; ps4 += vx * dz; ps5 += vy * dz;
            }
        }
        dc6i += pd;
        f[0] += pfx; f[1] += pfy; f[2] += pfz;
        if (!(OPT & VDW_OPT_NOEV)) {
            e += pe;
            s[0] += ps0; s[1] += ps1; s[2] += ps2; s[3] += ps3; s[4] += ps4; s[5] += ps5;
        }
    }

    if (OPT & VDW_OPT_NOEV) {
        acc[0] = dc6i;
        for (int c = 0; c < 3; c++) acc[1 + c] = f[c];
    } else {
        acc[0] = e; acc[1] = dc6i;
        for (int c = 0; c < 3; c++) acc[2 + c] = f[c];
        for (int c = 0; c < 6; c++) acc[5 + c] = s[c];
    }
}

template <int OPT = 0, typename R>
KANGD3_FN void vdw_write(const View<R> &v, int i, const double *acc) {
    if (OPT & VDW_OPT_NOEV) {
        v.dc6i[i] = static_cast<R>(acc[0]);
        v.f[3 * i] = acc[1]; v.f[3 * i + 1] = acc[2]; v.f[3 * i + 2] = acc[3];
        return;
    }
    v.dc6i[i] = static_cast<R>(acc[1]);
    v.f[3 * i] = acc[2]; v.f[3 * i + 1] = acc[3]; v.f[3 * i + 2] = acc[4];
    if (!v.ev) return;                                  // forces only (energy = False): no energy/virial buffer
    double *ev = v.ev + 7 * static_cast<long long>(i);
    ev[0] = 0.5 * acc[0];
    for (int c = 0; c < 6; c++) ev[1 + c] = 0.5 * acc[5 + c];
}

template <int OPT, typename R>
KANGD3_FN void atom_vdw(const View<R> &v, int i) {
    constexpr int NACC = (OPT & VDW_OPT_NOEV) ? VDW_NACC_NOEV : VDW_NACC;
    double acc[NACC];
    vdw_partial<OPT>(v, i, 0, 1, acc);
    vdw_write<OPT>(v, i, acc);
}

/* ---- pass 3b: three-body (ATM) term, optional ----
   E = s9 * sum_{i<j<k} C9 f(rbar) (1 + 3 cos_i cos_j cos_k) / (r_ij r_ik r_jk)^3
   C9 = ATM_SIGN * sqrt(C6_ij C6_ik C6_jk) (ATM_SIGN = +1: the energy has the sign of the Axilrod-Teller term),   f = 1 / (1 + 6 (sr9 R0av / rbar)^16)
   rbar = (r_ij r_ik r_jk)^(1/3),  R0av = (r0_ij r0_ik r0_jk)^(1/3),  sr9 = 4/3 (D3 original).
   With a = r_ij^2, b = r_ik^2, c = r_jk^2:  P = abc,  X = a+b-c, Y = a-b+c, Z = -a+b+c,
   1 + 3 cos cos cos = 1 + 0.375 XYZ / P.  Every triple is visited from each of its three atoms;
   atom i writes only its own force, dE/dCN_i, and one third of the energy and virial. */
constexpr double ATM_SR9 = 4.0 / 3.0;
constexpr double ATM_SIGN = 1.0;           // E > 0 for an equilateral triple (repulsive); sign fixed against simple-dftd3

/* Energy E of one triple and its derivatives with respect to a, b, c (Ea, Eb, Ec).
   ia = 1/a and ib = 1/b are precomputed per neighbor; NOEV = 1 skips Ec (virial only). */
template <int NOEV = 0, typename R>
KANGD3_FN void atm_triple_term(R a, R ia, R b, R ib, R c, R sr, R c9, R &E, R &Ea, R &Eb, R &Ec) {
    const R one = static_cast<R>(1.0);
    const R P = a * b * c;
    const R ic = one / c;
    const R iP = ia * ib * ic;
    const R X = a + b - c, Y = a - b + c, Z = -a + b + c;
    const R N = X * Y * Z;
    const R G = one + static_cast<R>(0.375) * N * iP;
    const R pm32 = iP * d3_rsqrt(P);                        // P^-3/2
    const R q = (sr * sr) * d3_rcbrt(P);
    const R q2 = q * q, q4 = q2 * q2;
    const R u = static_cast<R>(6.0) * q4 * q4;              // 6 (sr9 R0av / rbar)^16
    const R f = one / (one + u);
    const R F = G * pm32;
    E = c9 * f * F;
    const R YZ = Y * Z, XZ = X * Z, XY = X * Y;
    const R dNa = YZ + XZ - XY, dNb = YZ - XZ + XY;
    const R k = static_cast<R>(0.375) * iP, g15 = static_cast<R>(1.5) * G;
    // Guard u == +Inf (f == 0 -> 0*Inf = NaN) and avoid f*f underflow via f * (f * u).
    const R f2u = (f == static_cast<R>(0)) ? static_cast<R>(0) : (f * (f * u) * static_cast<R>(8.0 / 3.0));
    const R dFa = pm32 * (k * (dNa - N * ia) - g15 * ia);
    const R dFb = pm32 * (k * (dNb - N * ib) - g15 * ib);
    Ea = c9 * (f2u * ia * F + f * dFa);
    Eb = c9 * (f2u * ib * F + f * dFb);
    if (!NOEV) {
        const R dNc = -YZ + XZ + XY;
        const R dFc = pm32 * (k * (dNc - N * ic) - g15 * ic);
        Ec = c9 * (f2u * ic * F + f * dFc);
    }
}

/* Neighbor of atom i inside the ATM cutoff: displacement, precomputed r^2 and 1/r^2,
   C6_ij, dC6_ij/(C6_ij dCN_i), cbrt(r0_ij), type, and sorted index. */
template <typename R>
struct AtmNb {
    R x, y, z, r2, ir2;
    R c6, dc6r, r0c_it;
    int t, j;
};

/* accumulator of pass 3b (same layout as pass 3): energy/3, dc6i = -dE/dCN_i, force (3), virial (6)
   [or dc6i + force (3) when NOEV = 1] */
constexpr int ATM_NACC = 11;
constexpr int ATM_NACC_NOEV = 4;

/* Neighbors of atom i with r_ij^2 <= rthr3, over the cell offsets o0, o0 + ostride, ...
   FILL = false only counts them; FILL = true writes them to out[base], out[base + 1], ... in
   (offset, cell order) when base + cnt < cap and returns the count. */
template <typename R, bool FILL>
KANGD3_FN unsigned long long atm_gather(const View<R> &v, int i, int o0, int ostride, AtmNb<R> *out,
                                        unsigned long long base, unsigned long long cap = 0) {
    const Pos4<R> posi = v.pos[i];
    const int ti = posi.t, mi = v.mxc[ti];
    const R xi = posi.x, yi = posi.y, zi = posi.z;
    R pi[MAXC], dpi[MAXC];
    if (FILL)
        for (int a = 0; a < MAXC; a++) { pi[a] = v.p[i * MAXC + a]; dpi[a] = v.dp[i * MAXC + a]; }
    unsigned long long cnt = 0;
    for (int o = o0; o < v.noff_cn; o += ostride) {
        const R sx = v.offd_cn[3 * o] - xi, sy = v.offd_cn[3 * o + 1] - yi, sz = v.offd_cn[3 * o + 2] - zi;
        if (v.prune_cn && cell_out_of_range(v, sx, sy, sz, v.rthr3)) continue;
        const int *k = v.offk_cn + 3 * o;
        int cell;
        if (!neighbor_cell(v, v.cxyz + 3 * i, k, cell)) continue;
        const bool same_image = (k[0] == 0 && k[1] == 0 && k[2] == 0);
        const int jend = v.cell_start[cell + 1];
        for (int j = v.cell_start[cell]; j < jend; j++) {
            if (same_image && j == i) continue;
            const Pos4<R> pj = v.pos[j];
            const R dx = pj.x + sx, dy = pj.y + sy, dz = pj.z + sz;
            const R r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > v.rthr3) continue;
            if (FILL && base + cnt < cap) {
                const R *g = v.G + (static_cast<long long>(j) * v.nt + ti) * MAXC;
                R c6 = 0, dc6 = 0;
                for (int a = 0; a < mi; a++) { c6 += pi[a] * g[a]; dc6 += dpi[a] * g[a]; }
                AtmNb<R> &nb = out[base + cnt];
                nb.x = dx; nb.y = dy; nb.z = dz;
                nb.r2 = r2; nb.ir2 = static_cast<R>(1.0) / r2;
                nb.c6 = c6; nb.dc6r = (c6 > static_cast<R>(0)) ? (dc6 / c6) : static_cast<R>(0);
                nb.r0c_it = v.r0c[ti * v.nt + pj.t];
                nb.t = pj.t; nb.j = j;
            }
            cnt++;
        }
    }
    return cnt;
}

/* One triple (i, A, B) seen from atom i; pa = the p weights of atom A.j, sr_a = ATM_SR9 * A.r0c_it.
   Adds to acc (ATM_NACC or ATM_NACC_NOEV) and returns false when A and B are farther apart than the cutoff. */
template <typename R, typename Acc = R, int NOEV = 0>
KANGD3_FN bool atm_triple(const View<R> &v, const AtmNb<R> &A, const AtmNb<R> &B, const R *pa, R sr_a, int mj, Acc *acc) {
    const R ex = B.x - A.x, ey = B.y - A.y, ez = B.z - A.z;
    const R c2 = ex * ex + ey * ey + ez * ez;
    if (c2 > v.rthr3) return false;
    // C6 of the pair (j, k)
    const R *gk = v.G + (static_cast<long long>(B.j) * v.nt + A.t) * MAXC;
    R c6jk = 0;
    for (int a = 0; a < mj; a++) c6jk += pa[a] * gk[a];
    const R sr = sr_a * B.r0c_it * v.r0c[A.t * v.nt + B.t];
    const R c9 = static_cast<R>(ATM_SIGN) * v.s9 * d3_sqrt(A.c6 * B.c6 * c6jk);
    R E, Ea, Eb, Ec = 0;
    atm_triple_term<NOEV, R>(A.r2, A.ir2, B.r2, B.ir2, c2, sr, c9, E, Ea, Eb, Ec);
    const R two = static_cast<R>(2.0);
    // dc6i = -dE/dCN_i;  dE/dCN_i = E/2 * (dC6_ij/C6_ij + dC6_ik/C6_ik)
    const R dcn = static_cast<R>(0.5) * E * (A.dc6r + B.dc6r);
    const R fx = two * (Ea * A.x + Eb * B.x);
    const R fy = two * (Ea * A.y + Eb * B.y);
    const R fz = two * (Ea * A.z + Eb * B.z);
    if (NOEV) {
        acc[0] -= static_cast<Acc>(dcn);
        acc[1] += static_cast<Acc>(fx);
        acc[2] += static_cast<Acc>(fy);
        acc[3] += static_cast<Acc>(fz);
    } else {
        acc[0] += static_cast<Acc>(E * static_cast<R>(1.0 / 3.0));
        acc[1] -= static_cast<Acc>(dcn);
        acc[2] += static_cast<Acc>(fx);
        acc[3] += static_cast<Acc>(fy);
        acc[4] += static_cast<Acc>(fz);
        const R sa = static_cast<R>(-2.0 / 3.0) * Ea, sb = static_cast<R>(-2.0 / 3.0) * Eb, sc = static_cast<R>(-2.0 / 3.0) * Ec;
        acc[5] += static_cast<Acc>(sa * A.x * A.x + sb * B.x * B.x + sc * ex * ex);
        acc[6] += static_cast<Acc>(sa * A.y * A.y + sb * B.y * B.y + sc * ey * ey);
        acc[7] += static_cast<Acc>(sa * A.z * A.z + sb * B.z * B.z + sc * ez * ez);
        acc[8] += static_cast<Acc>(sa * A.x * A.y + sb * B.x * B.y + sc * ex * ey);
        acc[9] += static_cast<Acc>(sa * A.x * A.z + sb * B.x * B.z + sc * ex * ez);
        acc[10] += static_cast<Acc>(sa * A.y * A.z + sb * B.y * B.z + sc * ey * ez);
    }
    return true;
}

/* adds the result of pass 3b to the outputs of pass 3 (atom i writes only its own entries) */
template <int NOEV = 0, typename R>
KANGD3_FN void atm_write(const View<R> &v, int i, const double *acc) {
    if (NOEV) {
        v.dc6i[i] += static_cast<R>(acc[0]);
        v.f[3 * i] += acc[1]; v.f[3 * i + 1] += acc[2]; v.f[3 * i + 2] += acc[3];
        return;
    }
    v.dc6i[i] += static_cast<R>(acc[1]);
    v.f[3 * i] += acc[2]; v.f[3 * i + 1] += acc[3]; v.f[3 * i + 2] += acc[4];
    if (!v.ev) return;
    double *ev = v.ev + 7 * static_cast<long long>(i);
    ev[0] += acc[0];
    for (int c = 0; c < 6; c++) ev[1 + c] += acc[5 + c];
}

/* CPU version of pass 3b for atom i. Serial over triples. */
template <int NOEV = 0, typename R>
inline void atom_atm(const View<R> &v, int i) {
    const unsigned long long n_nb = atm_gather<R, false>(v, i, 0, 1, nullptr, 0);
    std::vector<AtmNb<R>> nb(static_cast<size_t>(n_nb));
    atm_gather<R, true>(v, i, 0, 1, nb.data(), 0, n_nb);
    constexpr int NACC = NOEV ? ATM_NACC_NOEV : ATM_NACC;
    double acc[NACC] = {0};
    const int n = static_cast<int>(nb.size());
    for (int a = 0; a < n; a++) {
        const R sr_a = static_cast<R>(ATM_SR9) * nb[a].r0c_it;
        const int mj = v.mxc[nb[a].t];
        const R *pa = v.p + nb[a].j * MAXC;
        for (int b = a + 1; b < n; b++) atm_triple<R, double, NOEV>(v, nb[a], nb[b], pa, sr_a, mj, acc);
    }
    atm_write<NOEV>(v, i, acc);
}

/* ---- pass 4: force and virial from the CN dependence of C6 ---- */
template <int NOEV = 0, typename R>
KANGD3_FN void cnforce_partial(const View<R> &v, int i, int o0, int ostride, double *acc) {
    const Pos4<R> pi = v.pos[i];
    const R rcov_i = v.rcov[pi.t];
    const R dc6i_i = v.dc6i[i];
    const R xi = pi.x, yi = pi.y, zi = pi.z;
    const R k1 = static_cast<R>(K1), one = static_cast<R>(1.0);

    double f[3] = {0.0, 0.0, 0.0};
    double s[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    for (int o = o0; o < v.noff_cn; o += ostride) {
        const R sx = v.offd_cn[3 * o] - xi, sy = v.offd_cn[3 * o + 1] - yi, sz = v.offd_cn[3 * o + 2] - zi;
        if (v.prune_cn && cell_out_of_range(v, sx, sy, sz, v.cnthr)) continue;
        const int *k = v.offk_cn + 3 * o;
        int cell;
        if (!neighbor_cell(v, v.cxyz + 3 * i, k, cell)) continue;
        const int jbeg = v.cell_start[cell], jend = v.cell_start[cell + 1];
        if (jbeg == jend) continue;
        const bool same_image = (k[0] == 0 && k[1] == 0 && k[2] == 0);

        R pfx = 0, pfy = 0, pfz = 0;
        R ps0 = 0, ps1 = 0, ps2 = 0, ps3 = 0, ps4 = 0, ps5 = 0;
        for (int j = jbeg; j < jend; j++) {
            if (same_image && j == i) continue;
            const Pos4<R> pj = v.pos[j];
            const R dx = pj.x + sx, dy = pj.y + sy, dz = pj.z + sz;
            const R r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > v.cnthr) continue;

            const R r_rc = d3_rsqrt(r2);
            const R rcov_sum = rcov_i + v.rcov[pj.t];
            const R expterm = d3_exp(-k1 * (rcov_sum * r_rc - one));
            const R dcnn = -k1 * rcov_sum * expterm / (r2 * (expterm + one) * (expterm + one));
            const R x1 = dcnn * (dc6i_i + v.dc6i[j]) * r_rc;

            const R vx = x1 * dx, vy = x1 * dy, vz = x1 * dz;
            if (j != i) { pfx -= vx; pfy -= vy; pfz -= vz; }
            if (!NOEV) {
                ps0 += vx * dx; ps1 += vy * dy; ps2 += vz * dz;
                ps3 += vx * dy; ps4 += vx * dz; ps5 += vy * dz;
            }
        }
        f[0] += pfx; f[1] += pfy; f[2] += pfz;
        if (!NOEV) {
            s[0] += ps0; s[1] += ps1; s[2] += ps2; s[3] += ps3; s[4] += ps4; s[5] += ps5;
        }
    }

    for (int c = 0; c < 3; c++) acc[c] = f[c];
    if (!NOEV)
        for (int c = 0; c < 6; c++) acc[3 + c] = s[c];
}

template <int NOEV = 0, typename R>
KANGD3_FN void cnforce_write(const View<R> &v, int i, const double *acc) {
    v.f[3 * i] += acc[0]; v.f[3 * i + 1] += acc[1]; v.f[3 * i + 2] += acc[2];
    if (NOEV || !v.ev) return;                          // forces only: no energy/virial buffer
    double *ev = v.ev + 7 * static_cast<long long>(i);
    for (int c = 0; c < 6; c++) ev[1 + c] += 0.5 * acc[3 + c];
}

template <int NOEV = 0, typename R>
KANGD3_FN void atom_cnforce(const View<R> &v, int i) {
    constexpr int NACC = NOEV ? CNF_NACC_NOEV : CNF_NACC;
    double acc[NACC];
    cnforce_partial<NOEV>(v, i, 0, 1, acc);
    cnforce_write<NOEV>(v, i, acc);
}

/* ======================================================================
   Part 4: host arrays in the working precision (uploaded to the GPU, or
   used directly by the CPU test)
   ====================================================================== */

template <typename R>
struct HostArrays {
    std::vector<Pos4<R>> pos;
    std::vector<R> offd_cn, offd_vdw, rcov, pairpar, r0ab, r0c;

    void set_types(const TypePars &tp, const Damping &d) {
        rcov.assign(tp.rcov.begin(), tp.rcov.end());
        r0ab.assign(tp.r0ab.begin(), tp.r0ab.end());
        r0c.assign(tp.r0c.begin(), tp.r0c.end());
        std::vector<double> pp;
        make_pairpar(tp, d, pp);
        pairpar.assign(pp.begin(), pp.end());
    }
    long offsets_gen = -1;      // generation of the offsets held in offd_cn / offd_vdw
    void set_geometry(const CellGrid &g) {
        pos.resize(g.n);
        for (int s = 0; s < g.n; s++) {
            const size_t k = 3 * static_cast<size_t>(s);
            pos[s] = Pos4<R>{static_cast<R>(g.xrel[k]), static_cast<R>(g.xrel[k + 1]), static_cast<R>(g.xrel[k + 2]), g.type[s]};
        }
        if (offsets_gen == g.offsets_gen) return;
        std::vector<R> d_cn(g.offd_cn.begin(), g.offd_cn.end());
        std::vector<R> d_vdw(g.offd_vdw.begin(), g.offd_vdw.end());
        offd_cn.swap(d_cn);
        offd_vdw.swap(d_vdw);
        offsets_gen = g.offsets_gen;
    }
};

}  // namespace kangd3

#endif  // KANGD3_CORE_H
