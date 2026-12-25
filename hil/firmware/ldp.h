/*
 * ldp.h
 * =====
 * The lithium deposition potential from the output of an observer, in plain C and single precision.
 *
 * The potentials of the DFN model follow from the reconstructed concentrations through its algebraic equations
 * (charge conservation in the two phases and Butler-Volmer kinetics on every node): g(z, p) = 0, with z the solid
 * potential on the nodes of the two electrodes and the electrolyte potential on all the nodes, and p the inputs they
 * depend on. alg.c (written by hil/ldp_export.py from the PyBaMM model) evaluates g, its Jacobian and the outputs;
 * this file builds p from the scaled POD coefficients of an observer and solves g = 0 with Newton iterations and a
 * backtracking line search, as srcs/potentials.py does on the PC: from the solution of the previous sample, then
 * from the cell at rest, then raising the current in steps from the cell at rest.
 *
 * Precision. The level of the electrolyte potential is fixed only by the balance of the reaction currents, whose
 * derivatives are far below the coefficients of the two Ohm's laws (1e5 to 1e6 in the scaled equations): with the
 * residual in single precision its rounding noise leaves that level, and so the deposition potential, uncertain by
 * a few millivolts (up to 8.8 mV on udds_fc3_0C, hil/ldp_host.py --port native --single). So the residual and the solution are in double precision (algd.c), and only the Jacobian and its
 * factorisation, which need not be exact, are in single precision (alg.c). LDP_SINGLE compiles everything in single
 * precision instead, to measure what that costs in accuracy and saves in time.
 *
 * Table of an observer (little endian, 32-bit words; hil/ldp_export.py):
 *   header   magic 'LDPT', version, n_coef, n_cs, n_ce, n_z
 *   floats   eps, floor, t_ref, 0
 *            b[n_cs + n_ce], A[n_cs + n_ce][n_coef]: q = b + A y, the stoichiometry on the last two radial nodes
 *                of every particle (negative then positive electrode) and the electrolyte concentration over c_e0
 *            ce_gain[n_ce], z0[n_z] (the potentials of the cell at rest)
 * q is brought back inside the domain of the model (stoichiometries and their surface value in [eps, 1 - eps],
 * electrolyte above floor); p = clipped stoichiometries, ce_gain * electrolyte, (T + 273.15) / t_ref, current.
 *
 * The table is used in place: it must stay valid and be aligned to 4 bytes.
 */
#ifndef LDP_H
#define LDP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LDP_MAGIC   0x5450444Cu   /* 'LDPT' */
#define LDP_VERSION 1u
#define LDP_HEADER  6u

enum { LDP_OK = 0, LDP_E_SIZE = -1, LDP_E_MAGIC = -2, LDP_E_VERSION = -3, LDP_E_SHAPE = -4 };

/* how a sample was solved */
enum { LDP_WARM = 0, LDP_REST = 1, LDP_CONTINUATION = 2, LDP_FAILED = 3 };

typedef struct {
    uint32_t n_coef, n_cs, n_ce, n_z;
    float eps, floor, t_ref;
    const float *b, *A, *ce_gain, *z0;
} ldp_table;

#ifdef LDP_SINGLE
typedef float ldp_real;
#else
typedef double ldp_real;      /* residual and solution */
#endif

typedef struct {
    ldp_real *wr, *g, *g1, *z1, *p;
    float *w, *jac, *dz, *scale, *zf, *gf, *pf, *nz;
    int *iw, *piv;
} ldp_work;

/* Reads the table at `blob` (`bytes` long). Returns LDP_OK or an error (LDP_E_SHAPE: not the model of alg.c). */
int ldp_open(ldp_table *t, const void *blob, size_t bytes);

/* Unknowns, inputs and values of the profile (nodes of the negative electrode) of the model compiled in. */
uint32_t ldp_unknowns(void);
uint32_t ldp_inputs(void);
uint32_t ldp_profile(void);

/* Working memory of the solver, in bytes (one for all the observers), and its layout on `mem` (aligned to 8). */
uint32_t ldp_work_bytes(void);
void ldp_bind(ldp_work *k, void *mem);

/* z[n_z] = the potentials of the cell at rest: the guess of the first sample of a trajectory. */
void ldp_rest(const ldp_table *t, ldp_real *z);

/* One sample. y: scaled coefficients of the observer; current [A, positive on discharge] at the sample time;
 * temp_C: cell temperature. z[n_z]: on input the guess (the solution of the previous sample, or ldp_rest), on
 * output the solution, or the cell at rest when nothing converged. dv[ldp_profile()]: solid minus electrolyte potential on the nodes of the
 * negative electrode [V], the last one next to the separator; volt: terminal voltage [V]. Returns LDP_WARM,
 * LDP_REST, LDP_CONTINUATION or LDP_FAILED (dv and volt are then not written). iterations: Newton steps taken. */
int ldp_solve(const ldp_table *t, ldp_work *k, const float *y, float current, float temp_C, ldp_real *z, float *dv,
              float *volt, uint32_t *iterations);

#ifdef __cplusplus
}
#endif

#endif
