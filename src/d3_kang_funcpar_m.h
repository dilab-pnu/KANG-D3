// Modified damping (D3M) parameters: Smith, Burns, Patkowski, Sherrill, J. Phys. Chem. Lett. 2016, 7, 2197.
// Only the eight functionals fitted in that work exist. Cross-checked against simple-dftd3 by test/run_tests.py.
//   zerom: s6, rs6, s8 (=s18), beta (stored in rs18); rs8 = 1
//   bjm  : s6, a1 (rs6), s8 (=s18), a2 (rs18, Bohr)
#ifndef KANGD3_FUNCPAR_M_H
#define KANGD3_FUNCPAR_M_H

namespace kangd3 {
static const FuncPar FUNCPAR_ZEROM[] = {
    {"b-lyp", 1.0, 1.279637, 1.841686, 0.01437},
    {"b-p", 1.0, 1.23346, 1.945174, 0.0},
    {"b2-plyp", 0.64, 1.313134, 0.717543, 0.016035},
    {"b3-lyp", 1.0, 1.338153, 1.532981, 0.013988},
    {"b97-d", 1.0, 1.151808, 1.020078, 0.035964},
    {"lc-wpbe", 1.0, 1.366361, 1.280619, 0.00316},
    {"pbe", 1.0, 2.340218, 0.0, 0.129434},
    {"pbe0", 1.0, 2.077949, 8.1e-05, 0.116755},
};

static const FuncPar FUNCPAR_BJM[] = {
    {"b-lyp", 1.0, 0.448486, 1.875007, 3.610679},
    {"b-p", 1.0, 0.82185, 3.140281, 2.728151},
    {"b2-plyp", 0.64, 0.486434, 0.67282, 3.656466},
    {"b3-lyp", 1.0, 0.278672, 1.466677, 4.606311},
    {"b97-d", 1.0, 0.240184, 1.206988, 3.864426},
    {"lc-wpbe", 1.0, 0.563761, 0.906564, 3.59368},
    {"pbe", 1.0, 0.012092, 0.35894, 5.938951},
    {"pbe0", 1.0, 0.007912, 0.528823, 6.162326},
};
}  // namespace kangd3
#endif
