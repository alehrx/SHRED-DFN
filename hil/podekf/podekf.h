/*
 * podekf.h
 * ========
 * C port of the POD-EKF of srcs/podekf.py (PODEKF with the defaults of scripts/podekf.py --fallback --exact, no
 * voltage bias): the state is the 26 POD coefficients of the DFN concentration fields,
 * the model the POD-Galerkin ROM of srcs/podrom.py (theta method, Newton on the coefficients and the potentials,
 * step Jacobian from the implicit function theorem), the measurement the terminal voltage plus the lithium and salt
 * pseudo-measurements; iterated update beyond the gate, Joseph form, admissibility guard, charge-conserving fallback
 * step. One filter instance (static state), no heap: what a microcontroller would run.
 *
 * The constants come from gen/pk_data.h and the DFN outputs from gen/pk_model.c (hil/podekf_export.py).
 */
#ifndef PODEKF_H
#define PODEKF_H

#include "pk_real.h"

typedef struct {
    int predict_fail, measure_fail, guard, ldp_fail, iterated, halved, steps, newton_it;
} pk_stats;

typedef struct {
    double soc, soc_sigma, ldp, ldp_sigma, V_pred, innov, nis;
    double t_total, t_model, t_ldp;      /* seconds, if pk_clock is set */
} pk_out;

extern double (*pk_clock)(void);     /* wall clock in seconds (optional, set by the caller) */
extern pk_stats pk_st;

/* Initial state x0 (PK_NA coefficients), diagonal of P0, temperature [C] and measured current [A] of sample 0. */
void pk_init(const double *x0, const double *P0diag, double T0, double I0);

/* Sample k: I_mean the mean current over the last period [A], T_prev / T_now the temperatures at the previous and
   at this sample [C], I_meas, V_meas the current and voltage read at the sample time. k = 0 only updates. */
void pk_sample(int k, double I_mean, double T_prev, double T_now, double I_meas, double V_meas, pk_out *out);

/* Posterior coefficients (PK_NA) and covariance (PK_NA x PK_NA, row-major). */
const pk_real *pk_state(void);
const pk_real *pk_cov(void);

/* Bytes of the static working memory of the filter and of the generated model. */
long pk_ram_bytes(void);

#ifdef PK_EXT_ALLOC
/* With -DPK_EXT_ALLOC the four large work blocks are not static: the caller gives them once, before pk_init, with
   pk_alloc. alloc(bytes, block) returns the memory of one block (for a double, aligned to 8 bytes) or NULL;
   pk_alloc returns 1 if all four were given. The blocks, from the most to the least used by the arithmetic: */
#define PK_BLOCK_NEWTON 0    /* Jacobian of the step equations (LU of 126 x 126) and its right-hand sides */
#define PK_BLOCK_ALG 1       /* Jacobian of the algebraic equations (LU of 100 x 100) */
#define PK_BLOCK_CASADI 2    /* work vector of the generated model */
#define PK_BLOCK_EVAL 3      /* outputs of the model and their derivatives */
#define PK_NBLOCKS 4
unsigned long pk_block_bytes(int block);
int pk_alloc(void *(*alloc)(unsigned long bytes, int block));
#endif

#endif
