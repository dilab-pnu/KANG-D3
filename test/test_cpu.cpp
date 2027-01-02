/* CPU driver for the cell-list D3 workers in src/d3_kang_core.h.

   It runs exactly the per-atom functions that the GPU kernels call, so the
   physics and the cell traversal can be checked without a GPU.

   Build:  g++ -O2 -fopenmp -I../src test_cpu.cpp -o test_cpu
   Usage:  ./test_cpu structure.txt {zero|bj|zerom|bjm} functional {fp32|fp64} rthr cnthr cell_width_bohr out.txt

   structure.txt:
     n
     ax ay az          (lattice rows, Angstrom)
     bx by bz
     cx cy cz
     px py pz          (periodic flags 0/1)
     Z x y z           (n lines, Angstrom)

   out.txt (atomic units, original atom order):
     energy
     virial xx yy zz xy xz yz
     n lines: fx fy fz cn
*/

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "d3_kang_pars.h"
#include "d3_kang_core.h"

using namespace kangd3;

/* Emulation of the GPU group kernels: atom i is split over tpa threads that take every
   tpa-th cell offset, and the partial sums are reduced with the same tree as the kernel.
   Enabled with the environment variable KANGD3_TEST_TPA = 2, 4, ..., 512 (unset or 1: one
   thread per atom). */
static int TPA = 1;
template <int NACC>
static void tree_reduce(std::vector<double> &sh) {
    for (int half = TPA / 2; half > 0; half >>= 1)
        for (int t = 0; t < half; t++)
            for (int c = 0; c < NACC; c++) sh[c * TPA + t] += sh[c * TPA + t + half];
}
template <typename R>
static void group_cn(const View<R> &v, int i) {
    std::vector<double> sh(TPA);
    for (int t = 0; t < TPA; t++) sh[t] = cn_partial(v, i, t, TPA);
    tree_reduce<1>(sh);
    v.cn[i] = static_cast<R>(sh[0]);
}
template <typename R>
static void group_vdw(const View<R> &v, int i) {
    std::vector<double> sh(VDW_NACC * TPA);
    double acc[VDW_NACC], tot[VDW_NACC];
    for (int t = 0; t < TPA; t++) {
        vdw_partial<0>(v, i, t, TPA, acc);
        for (int c = 0; c < VDW_NACC; c++) sh[c * TPA + t] = acc[c];
    }
    tree_reduce<VDW_NACC>(sh);
    for (int c = 0; c < VDW_NACC; c++) tot[c] = sh[c * TPA];
    vdw_write(v, i, tot);
}
template <typename R>
static void group_cnforce(const View<R> &v, int i) {
    std::vector<double> sh(CNF_NACC * TPA);
    double acc[CNF_NACC], tot[CNF_NACC];
    for (int t = 0; t < TPA; t++) {
        cnforce_partial(v, i, t, TPA, acc);
        for (int c = 0; c < CNF_NACC; c++) sh[c * TPA + t] = acc[c];
    }
    tree_reduce<CNF_NACC>(sh);
    for (int c = 0; c < CNF_NACC; c++) tot[c] = sh[c * TPA];
    cnforce_write(v, i, tot);
}

template <typename R>
static void assert_no_subnormal(const char *name, const std::vector<R> &buf) {
    for (size_t idx = 0; idx < buf.size(); idx++) {
        if (std::fpclassify(buf[idx]) == FP_SUBNORMAL) {
            std::fprintf(stderr, "ERROR: subnormal stored in %s[%zu] = %.17g\n",
                         name, idx, static_cast<double>(buf[idx]));
            std::exit(1);
        }
    }
}

template <typename R>
static void run(const CellGrid &g, const TypePars &tp, const Damping &dmp, double rthr, double cnthr,
                double &energy, double *virial, std::vector<double> &f_out, std::vector<double> &cn_out) {
    const int n = g.n, nt = tp.nt;
    HostArrays<R> h;
    h.set_types(tp, dmp);
    h.set_geometry(g);

    std::vector<R> cn(n), p(n * MAXC), dp(n * MAXC), G(static_cast<size_t>(n) * nt * MAXC), dc6i(n);
    std::vector<double> f(3 * static_cast<size_t>(n)), ev(7 * static_cast<size_t>(n));

    View<R> v;
    v.n = n; v.nt = nt;
    for (int d = 0; d < 3; d++) { v.nc[d] = g.nc[d]; v.periodic[d] = g.periodic[d]; }
    v.damping = dmp.type;
    v.bz6 = (dmp.type == DAMP_ZEROM) ? dmp.beta / dmp.a1 : 0.0;
    v.bz8 = (dmp.type == DAMP_ZEROM) ? dmp.beta / dmp.a2 : 0.0;
    v.rthr = static_cast<R>(rthr); v.cnthr = static_cast<R>(cnthr);
    v.s6 = static_cast<R>(dmp.s6);
    v.pos = h.pos.data(); v.cxyz = g.cxyz.data(); v.cell_start = g.cell_start.data();
    v.noff_cn = static_cast<int>(g.offk_cn.size() / 3); v.noff_vdw = static_cast<int>(g.offk_vdw.size() / 3);
    v.offk_cn = g.offk_cn.data(); v.offd_cn = h.offd_cn.data();
    v.offk_vdw = g.offk_vdw.data(); v.offd_vdw = h.offd_vdw.data();
    v.rcov = h.rcov.data(); v.pairpar = h.pairpar.data();
    v.c6ref = tp.c6ref.data(); v.cnref = tp.cnref.data(); v.mxc = tp.mxc.data();
    // ATM (three-body) term: KANGD3_TEST_ATM = squared cutoff in Bohr^2 (must not exceed cnthr)
    bool use_atm = false;
    if (const char *e = std::getenv("KANGD3_TEST_ATM")) {
        use_atm = true; v.rthr3 = static_cast<R>(std::atof(e)); v.s9 = static_cast<R>(1.0); v.r0c = h.r0c.data();
        if (std::atof(e) > cnthr) { std::fprintf(stderr, "KANGD3_TEST_ATM must not exceed cnthr\n"); std::exit(1); }
    }
    v.cn = cn.data(); v.p = p.data(); v.dp = dp.data(); v.G = G.data(); v.dc6i = dc6i.data();
    const bool noev = std::getenv("KANGD3_TEST_NOEV") != nullptr;   // forces only: no energy/virial buffer (v.ev = nullptr)
    v.f = f.data(); v.ev = noev ? nullptr : ev.data();

    if (const char *e = std::getenv("KANGD3_TEST_TPA")) TPA = std::atoi(e);
    if (TPA < 1 || TPA > 512 || (TPA & (TPA - 1))) { std::fprintf(stderr, "KANGD3_TEST_TPA must be 1, 2, 4, ..., 512\n"); std::exit(1); }
    const bool block = TPA > 1;
    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n; i++) { if (block) group_cn(v, i); else atom_cn(v, i); }
    #pragma omp parallel for
    for (int i = 0; i < n; i++) atom_weights(v, i);
    assert_no_subnormal("p", p);
    assert_no_subnormal("dp", dp);
    assert_no_subnormal("G", G);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n; i++) { if (block) group_vdw(v, i); else if (noev) atom_vdw<VDW_OPT_NOEV>(v, i); else atom_vdw<0>(v, i); }
    assert_no_subnormal("dc6i(vdw)", dc6i);
    if (use_atm) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < n; i++) atom_atm(v, i);
        assert_no_subnormal("dc6i(atm)", dc6i);
    }
    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n; i++) { if (block) group_cnforce(v, i); else atom_cnforce(v, i); }

    energy = 0.0;
    for (int c = 0; c < 6; c++) virial[c] = 0.0;
    f_out.assign(3 * static_cast<size_t>(n), 0.0);
    cn_out.assign(n, 0.0);
    for (int s = 0; s < n; s++) {
        const int i = g.order[s];
        if (!noev) {
            energy += ev[7 * static_cast<size_t>(s)];
            for (int c = 0; c < 6; c++) virial[c] += ev[7 * static_cast<size_t>(s) + 1 + c];
        }
        for (int k = 0; k < 3; k++) f_out[3 * static_cast<size_t>(i) + k] = f[3 * static_cast<size_t>(s) + k];
        cn_out[i] = cn[s];
    }
}

int main(int argc, char **argv) {
    if (argc != 9) {
        fprintf(stderr, "usage: %s structure.txt {zero|original|bj|zerom|bjm} functional {fp32|fp64} rthr cnthr cell_width_bohr out.txt\n", argv[0]);
        return 1;
    }
    FILE *fp = fopen(argv[1], "r");
    if (!fp) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    int n;
    double lat[9];
    int periodic[3];
    if (fscanf(fp, "%d", &n) != 1 || n < 0) return 1;
    for (int k = 0; k < 9; k++) if (fscanf(fp, "%lf", &lat[k]) != 1) return 1;
    for (int k = 0; k < 3; k++) if (fscanf(fp, "%d", &periodic[k]) != 1) return 1;
    std::vector<int> Zatom(n);
    std::vector<double> x(3 * static_cast<size_t>(n));
    for (int i = 0; i < n; i++)
        if (fscanf(fp, "%d %lf %lf %lf", &Zatom[i], &x[3 * i], &x[3 * i + 1], &x[3 * i + 2]) != 4) return 1;
    fclose(fp);

    // atom types = distinct atomic numbers in order of first appearance
    std::vector<int> Z, type(n);
    for (int i = 0; i < n; i++) {
        int t = -1;
        for (size_t k = 0; k < Z.size(); k++) if (Z[k] == Zatom[i]) t = static_cast<int>(k);
        if (t < 0) { Z.push_back(Zatom[i]); t = static_cast<int>(Z.size()) - 1; }
        type[i] = t;
    }

    const std::string damp_name = argv[2], functional = argv[3], prec = argv[4];
    const double rthr = atof(argv[5]), cnthr = atof(argv[6]), cell_width = atof(argv[7]);

    TypePars tp;
    load_type_pars(Z, tp);
#ifdef TEST_SDFTD3_CONSTANTS
    // Test-only: rebuild r2r4 and rcov for H, C, Al the way simple-dftd3 does (from the unrounded
    // source values and the CODATA Bohr radius), so that the comparison isolates the code itself.
    for (size_t t = 0; t < Z.size(); t++) {
        double r4r2 = 0.0, rcov_ang = 0.0;
        if (Z[t] == 1)  { r4r2 = 8.0589;  rcov_ang = 0.32; }
        if (Z[t] == 6)  { r4r2 = 7.8715;  rcov_ang = 0.75; }
        if (Z[t] == 13) { r4r2 = 17.7210; rcov_ang = 1.13; }
        if (r4r2 == 0.0) { fprintf(stderr, "TEST_SDFTD3_CONSTANTS supports H, C, Al only\n"); return 1; }
        tp.r2r4[t] = std::sqrt(0.5 * r4r2 * std::sqrt(static_cast<double>(Z[t])));
        tp.rcov[t] = 4.0 / 3.0 * rcov_ang / KANGD3_PARAM_AU_TO_ANG;
    }
#endif
    int damp_type = -1;
    if (damp_name == "zero" || damp_name == "original") damp_type = DAMP_ZERO;
    else if (damp_name == "bj") damp_type = DAMP_BJ;
    else if (damp_name == "zerom") damp_type = DAMP_ZEROM;
    else if (damp_name == "bjm") damp_type = DAMP_BJM;
    else {
        fprintf(stderr, "unknown damping %s\n", damp_name.c_str());
        return 1;
    }
    Damping dmp;
    if (!set_damping(damp_type, functional, dmp)) {
        fprintf(stderr, "unknown functional %s\n", functional.c_str());
        return 1;
    }

    const double origin[3] = {0.0, 0.0, 0.0};
    CellGrid g;
    auto t0 = std::chrono::steady_clock::now();
    g.build(n, x.data(), type.data(), lat, origin, periodic, rthr, cnthr, cell_width);
    auto t1 = std::chrono::steady_clock::now();

    double energy, virial[6];
    std::vector<double> f, cn;
    if (prec == "fp32") run<float>(g, tp, dmp, rthr, cnthr, energy, virial, f, cn);
    else                run<double>(g, tp, dmp, rthr, cnthr, energy, virial, f, cn);
    auto t2 = std::chrono::steady_clock::now();

    fprintf(stderr, "n=%d cells=%dx%dx%d offsets(cn)=%zu offsets(vdw)=%zu build=%.3fs compute=%.3fs\n",
            n, g.nc[0], g.nc[1], g.nc[2], g.offk_cn.size() / 3, g.offk_vdw.size() / 3,
            std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());

    FILE *fo = fopen(argv[8], "w");
    if (!fo) { fprintf(stderr, "cannot open %s for writing\n", argv[8]); return 1; }
    fprintf(fo, "%.17g\n", energy);
    fprintf(fo, "%.17g %.17g %.17g %.17g %.17g %.17g\n", virial[0], virial[1], virial[2], virial[3], virial[4], virial[5]);
    for (int i = 0; i < n; i++)
        fprintf(fo, "%.17g %.17g %.17g %.17g\n", f[3 * i], f[3 * i + 1], f[3 * i + 2], cn[i]);
    fclose(fo);
    return 0;
}
