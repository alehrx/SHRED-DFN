/*
 * podekf.c
 * ========
 * C port of srcs/podrom.py (PODROM: evaluate, consistent, step, advance, fallback) and srcs/podekf.py (PODEKF.run)
 * for the fresh cell. Every function mirrors the Python one of the same name; matrices are row-major.
 */
#include <math.h>
#include <string.h>

#include "podekf.h"
#include "gen/pk_data.h"
#include "gen/pk_model.h"

#ifndef PK_TOL
#ifdef PK_FLOAT
#define PK_TOL 2e-3          /* residual floor of the float32 evaluation (cancellation in the electrolyte rows) */
#else
#define PK_TOL 1e-9
#endif
#endif
#define NA PK_NA
#define NALG PK_NALG
#define NZ (PK_NA + PK_NALG)
#define NM (1 + PK_NLI)
#define CE_OFF (PK_NA_N + PK_NA_P)

double (*pk_clock)(void) = 0;
pk_stats pk_st;

static double now(void) { return pk_clock ? pk_clock() : 0.0; }

/* ---------------------------------------------------------------------------------------------------------------- */
/* dense linear algebra                                                                                             */
/* ---------------------------------------------------------------------------------------------------------------- */
static int lu_factor(int n, pk_real *A, int *piv)
{
    for (int k = 0; k < n; k++) {
        int p = k;
        pk_real m = fabs(A[k * n + k]);
        for (int i = k + 1; i < n; i++)
            if (fabs(A[i * n + k]) > m) { m = fabs(A[i * n + k]); p = i; }
        piv[k] = p;
        if (m == 0 || !isfinite(m)) return -1;
        if (p != k)
            for (int j = 0; j < n; j++) { pk_real t = A[k * n + j]; A[k * n + j] = A[p * n + j]; A[p * n + j] = t; }
        pk_real inv = 1 / A[k * n + k];
        for (int i = k + 1; i < n; i++) {
            pk_real l = A[i * n + k] * inv;
            A[i * n + k] = l;
            if (l != 0)
                for (int j = k + 1; j < n; j++) A[i * n + j] -= l * A[k * n + j];
        }
    }
    return 0;
}

/* B (n x nrhs) <- A^-1 B */
static void lu_solve(int n, const pk_real *LU, const int *piv, pk_real *B, int nrhs)
{
    for (int k = 0; k < n; k++)
        if (piv[k] != k)
            for (int j = 0; j < nrhs; j++) { pk_real t = B[k * nrhs + j]; B[k * nrhs + j] = B[piv[k] * nrhs + j]; B[piv[k] * nrhs + j] = t; }
    for (int i = 1; i < n; i++)
        for (int k = 0; k < i; k++) {
            pk_real l = LU[i * n + k];
            if (l != 0) for (int j = 0; j < nrhs; j++) B[i * nrhs + j] -= l * B[k * nrhs + j];
        }
    for (int i = n - 1; i >= 0; i--) {
        for (int k = i + 1; k < n; k++) {
            pk_real u = LU[i * n + k];
            if (u != 0) for (int j = 0; j < nrhs; j++) B[i * nrhs + j] -= u * B[k * nrhs + j];
        }
        pk_real inv = 1 / LU[i * n + i];
        for (int j = 0; j < nrhs; j++) B[i * nrhs + j] *= inv;
    }
}

/* b <- A^-T b */
static void lu_solve_t(int n, const pk_real *LU, const int *piv, pk_real *b)
{
    for (int i = 0; i < n; i++) {                 /* U^T z = b */
        pk_real s = b[i];
        for (int k = 0; k < i; k++) s -= LU[k * n + i] * b[k];
        b[i] = s / LU[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {            /* L^T w = z */
        pk_real s = b[i];
        for (int k = i + 1; k < n; k++) s -= LU[k * n + i] * b[k];
        b[i] = s;
    }
    for (int k = n - 1; k >= 0; k--)
        if (piv[k] != k) { pk_real t = b[k]; b[k] = b[piv[k]]; b[piv[k]] = t; }
}

static pk_real maxabs(const pk_real *v, int n, int *finite)
{
    pk_real m = 0;
    *finite = 1;
    for (int i = 0; i < n; i++) {
        if (!isfinite(v[i])) { *finite = 0; return INFINITY; }
        if (fabs(v[i]) > m) m = fabs(v[i]);
    }
    return m;
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* the ROM: inputs, fields, evaluation                                                                              */
/* ---------------------------------------------------------------------------------------------------------------- */
typedef struct { pk_real TK, I, Dn, Dp; } inp;

static inp inputs(double T_C, double I)
{
    double TK = T_C + 273.15;
    inp u = {(pk_real)TK, (pk_real)I,
             (pk_real)(pk_D1_n * exp(pk_Dslope_n * (1 / TK - 1 / PK_DT1))),
             (pk_real)(pk_D1_p * exp(pk_Dslope_p * (1 / TK - 1 / PK_DT1)))};
    return u;
}

/* the three fields: modes, mean, factor to the PyBaMM state, rows of the state, offset in a, modes, nodes */
typedef struct { const pk_real *modes, *mean, *fac; int row, off, nc, nn; } field;
static const field FLD[3] = {
    {pk_modes_cn, pk_mean_cn, pk_fac_cn, PK_ROW_CN, 0, PK_NA_N, PK_NXN * PK_NRN},
    {pk_modes_cp, pk_mean_cp, pk_fac_cp, PK_ROW_CP, PK_NA_N, PK_NA_P, PK_NXP * PK_NRP},
    {pk_modes_ce, pk_mean_ce, pk_fac_ce, PK_ROW_CE, CE_OFF, PK_NA_E, PK_NE},
};

/* The large work arrays. On the PC they are static. With -DPK_EXT_ALLOC (the board, whose internal RAM cannot hold
   them all in double precision) they are four blocks that the caller places with pk_alloc before pk_init. */
#ifdef PK_EXT_ALLOC
#define PK_BIG(type, name, n) static type (*name##_p)[n]
#else
#define PK_BIG(type, name, n) static type name[n]
#endif

/* the evaluation: outputs, reduced right-hand side and their derivatives */
typedef struct {
    pk_real y[PK_ND + NALG], o[PK_NO], jnz[PK_JNNZ];
    unsigned char floored[PK_NE];
    pk_real fa[NA], fa_a[NA * NA], fa_y[NA * NALG];
    pk_real g_a[NALG * NA], g_y[NALG * NALG];
    pk_real V_a[NA], V_y[NALG], ldp_a[NA], ldp_y[NALG];
} ev_t;
#ifdef PK_EXT_ALLOC
static ev_t *ev_p;
#define ev (*ev_p)
#define cw_w (*cw_w_p)
#define M_alg (*M_alg_p)
#define Jz (*Jz_p)
#define Bz (*Bz_p)
#else
static ev_t ev;
#endif

static casadi_int cw_iw[pk_Jo_SZ_IW > pk_o_SZ_IW ? pk_Jo_SZ_IW : pk_o_SZ_IW];
PK_BIG(casadi_real, cw_w, pk_Jo_SZ_W > pk_o_SZ_W ? pk_Jo_SZ_W : pk_o_SZ_W);

static void ystate(const pk_real *a, const pk_real *ya, const inp *u)
{
    pk_real *y = ev.y;
    for (int i = 0; i < PK_ND; i++) y[i] = pk_e0[i];
    for (int f = 0; f < 3; f++) {
        const field *F = &FLD[f];
        for (int i = 0; i < F->nn; i++) {
            pk_real s = 0;
            const pk_real *m = F->modes + i * F->nc;
            for (int j = 0; j < F->nc; j++) s += m[j] * a[F->off + j];
            y[F->row + i] += F->fac[i] * s;
        }
    }
    y[PK_ROW_T] += pk_eT * u->TK;
    for (int i = 0; i < PK_NE; i++) {
        ev.floored[i] = y[PK_SE0 + i] < pk_e_floor[i];
        if (ev.floored[i]) y[PK_SE0 + i] = pk_e_floor[i];
    }
    memcpy(y + PK_ND, ya, NALG * sizeof(pk_real));
}

static void reduced_rhs(const pk_real *a, const inp *u)
{
    for (int i = 0; i < PK_NA_N; i++) {
        pk_real s = pk_k_n[i];
        for (int j = 0; j < PK_NA_N; j++) s += pk_K_n[i * PK_NA_N + j] * a[j];
        s *= u->Dn;
        for (int j = 0; j < PK_NXN; j++) s += pk_Bt_n[i * PK_NXN + j] * ev.o[PK_JN0 + j];
        ev.fa[i] = s;
    }
    for (int i = 0; i < PK_NA_P; i++) {
        pk_real s = pk_k_p[i];
        for (int j = 0; j < PK_NA_P; j++) s += pk_K_p[i * PK_NA_P + j] * a[PK_NA_N + j];
        s *= u->Dp;
        for (int j = 0; j < PK_NXP; j++) s += pk_Bt_p[i * PK_NXP + j] * ev.o[PK_JP0 + j];
        ev.fa[PK_NA_N + i] = s;
    }
    for (int i = 0; i < PK_NA_E; i++) {
        pk_real s = 0;
        for (int j = 0; j < PK_NE; j++) s += pk_Pe[i * PK_NE + j] * ev.o[PK_FE0 + j];
        ev.fa[CE_OFF + i] = s;
    }
}

/* a derivative w (length nc, columns off..off+nc of a) or a single column cy of y_a, of output row r */
static void dispatch(int r, int off, int nc, const pk_real *w, int cy, pk_real v)
{
    if (r < PK_FE0) {
        if (w) for (int j = 0; j < nc; j++) ev.g_a[r * NA + off + j] += w[j];
        else ev.g_y[r * NALG + cy] += v;
    } else if (r < PK_JN0) {
        int c = r - PK_FE0;
        for (int i = 0; i < PK_NA_E; i++) {
            pk_real b = pk_Pe[i * PK_NE + c];
            if (w) for (int j = 0; j < nc; j++) ev.fa_a[(CE_OFF + i) * NA + off + j] += b * w[j];
            else ev.fa_y[(CE_OFF + i) * NALG + cy] += b * v;
        }
    } else if (r < PK_JP0) {
        int c = r - PK_JN0;
        for (int i = 0; i < PK_NA_N; i++) {
            pk_real b = pk_Bt_n[i * PK_NXN + c];
            if (w) for (int j = 0; j < nc; j++) ev.fa_a[i * NA + off + j] += b * w[j];
            else ev.fa_y[i * NALG + cy] += b * v;
        }
    } else if (r < PK_IV) {
        int c = r - PK_JP0;
        for (int i = 0; i < PK_NA_P; i++) {
            pk_real b = pk_Bt_p[i * PK_NXP + c];
            if (w) for (int j = 0; j < nc; j++) ev.fa_a[(PK_NA_N + i) * NA + off + j] += b * w[j];
            else ev.fa_y[(PK_NA_N + i) * NALG + cy] += b * v;
        }
    } else if (r == PK_IV) {
        if (w) for (int j = 0; j < nc; j++) ev.V_a[off + j] += w[j];
        else ev.V_y[cy] += v;
    } else {
        if (w) for (int j = 0; j < nc; j++) ev.ldp_a[off + j] += w[j];
        else ev.ldp_y[cy] += v;
    }
}

/* outputs at (a, ya, u); with jac also the derivatives with respect to a and y_a (srcs/podrom.PODROM.evaluate) */
static void evaluate(const pk_real *a, const pk_real *ya, const inp *u, int jac)
{
    const casadi_real *arg[pk_Jo_SZ_ARG] = {0};
    casadi_real *res[pk_Jo_SZ_RES] = {0};
    pk_real I = u->I;
    ystate(a, ya, u);
    arg[0] = ev.y; arg[1] = &I; arg[2] = 0;
    res[0] = ev.o;
    if (jac) {
        res[1] = ev.jnz;
        pk_Jo(arg, res, cw_iw, cw_w, 0);
    } else {
        pk_o(arg, res, cw_iw, cw_w, 0);
    }
    reduced_rhs(a, u);
    if (!jac) return;
    memset(ev.fa_a, 0, sizeof ev.fa_a); memset(ev.fa_y, 0, sizeof ev.fa_y);
    memset(ev.g_a, 0, sizeof ev.g_a); memset(ev.g_y, 0, sizeof ev.g_y);
    memset(ev.V_a, 0, sizeof ev.V_a); memset(ev.V_y, 0, sizeof ev.V_y);
    memset(ev.ldp_a, 0, sizeof ev.ldp_a); memset(ev.ldp_y, 0, sizeof ev.ldp_y);
    const casadi_int *sp = pk_Jo_sparsity_out(1);
    const casadi_int ncol = sp[1], *colind = sp + 2, *row = sp + 2 + ncol + 1;
    pk_real w[16];
    for (casadi_int c = 0; c < ncol; c++) {
        if (colind[c] == colind[c + 1]) continue;
        if (c < PK_ND) {                             /* y_d = e0 + E a: chain rule with the block of the field */
            const field *F = 0;
            int li = 0;
            for (int f = 0; f < 3; f++)
                if (c >= FLD[f].row && c < FLD[f].row + FLD[f].nn) { F = &FLD[f]; li = (int)c - F->row; }
            if (!F) continue;
            if (F == &FLD[2] && ev.floored[li]) continue;
            for (casadi_int k = colind[c]; k < colind[c + 1]; k++) {
                pk_real v = ev.jnz[k] * F->fac[li];
                for (int j = 0; j < F->nc; j++) w[j] = v * F->modes[li * F->nc + j];
                dispatch((int)row[k], F->off, F->nc, w, 0, 0);
            }
        } else {
            for (casadi_int k = colind[c]; k < colind[c + 1]; k++)
                dispatch((int)row[k], 0, 0, 0, (int)(c - PK_ND), ev.jnz[k]);
        }
    }
    for (int i = 0; i < PK_NA_N; i++)
        for (int j = 0; j < PK_NA_N; j++) ev.fa_a[i * NA + j] += u->Dn * pk_K_n[i * PK_NA_N + j];
    for (int i = 0; i < PK_NA_P; i++)
        for (int j = 0; j < PK_NA_P; j++) ev.fa_a[(PK_NA_N + i) * NA + PK_NA_N + j] += u->Dp * pk_K_p[i * PK_NA_P + j];
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* potentials, step, advance, fallback                                                                              */
/* ---------------------------------------------------------------------------------------------------------------- */
PK_BIG(pk_real, M_alg, NALG * NALG);
static int piv_alg[NALG];

/* potentials consistent with a at u: Newton from the guess, then from the cell at rest (PODROM.consistent) */
static int consistent(const pk_real *a, const inp *u, const pk_real *guess, pk_real *out)
{
    static pk_real ya[NALG], dy[NALG], yt[NALG];
    for (int attempt = guess ? 0 : 1; attempt < 2; attempt++) {
        memcpy(ya, attempt == 0 ? guess : pk_ya_rest, sizeof ya);
        for (int it = 0; it < 50; it++) {
            int fin;
            evaluate(a, ya, u, 1);
            pk_real n = maxabs(ev.o, NALG, &fin);
            if (!fin) break;
            if (n <= PK_TOL) { memcpy(out, ya, sizeof ya); return 1; }
            memcpy(M_alg, ev.g_y, sizeof M_alg);
            if (lu_factor(NALG, M_alg, piv_alg)) break;
            for (int i = 0; i < NALG; i++) dy[i] = -ev.o[i];
            lu_solve(NALG, M_alg, piv_alg, dy, 1);
            pk_real s = 1;
            int found = 0;
            while (s > 1e-6) {
                for (int i = 0; i < NALG; i++) yt[i] = ya[i] + s * dy[i];
                evaluate(a, yt, u, 0);
                pk_real n1 = maxabs(ev.o, NALG, &fin);
                if (fin && n1 < (1 - 0.1 * s) * n) { found = 1; break; }
                s /= 2;
            }
            if (!found) break;
            for (int i = 0; i < NALG; i++) ya[i] += s * dy[i];
        }
    }
    return 0;
}

PK_BIG(pk_real, Jz, NZ * NZ);
PK_BIG(pk_real, Bz, NZ * NA);
static pk_real rz[NZ], dz[NZ];
static int piv_z[NZ];

/* residual of the step equations (and its Jacobian into Jz) at (a, ya) */
static void residual(const pk_real *a, const pk_real *ya, const pk_real *a0, const pk_real *f0, const inp *u,
                     pk_real h, pk_real th, int jac)
{
    evaluate(a, ya, u, jac);
    for (int i = 0; i < NA; i++) rz[i] = a[i] - a0[i] - h * (th * ev.fa[i] + (1 - th) * f0[i]);
    for (int i = 0; i < NALG; i++) rz[NA + i] = ev.o[i];
    if (!jac) return;
    for (int i = 0; i < NA; i++) {
        for (int j = 0; j < NA; j++) Jz[i * NZ + j] = (i == j) - h * th * ev.fa_a[i * NA + j];
        for (int j = 0; j < NALG; j++) Jz[i * NZ + NA + j] = -h * th * ev.fa_y[i * NALG + j];
    }
    for (int i = 0; i < NALG; i++) {
        memcpy(Jz + (NA + i) * NZ, ev.g_a + i * NA, NA * sizeof(pk_real));
        memcpy(Jz + (NA + i) * NZ + NA, ev.g_y + i * NALG, NALG * sizeof(pk_real));
    }
}

/* one step of the theta method (PODROM.step): a1, ya1 and Fs = d a1 / d a0; returns 0 if Newton fails */
static int step(const pk_real *a0, const pk_real *ya0, const inp *u, pk_real h, pk_real th, pk_real *a1, pk_real *ya1,
                pk_real *Fs)
{
    static pk_real a[NA], ya[NALG], f0[NA], F0[NA * NA], X[NALG * NA], at[NA], yt[NALG];
    pk_st.steps++;
    memcpy(a, a0, sizeof a);
    memcpy(ya, ya0, sizeof ya);
    memset(f0, 0, sizeof f0);
    memset(F0, 0, sizeof F0);
    if (th < 1) {
        if (!consistent(a0, u, ya0, ya)) return 0;
        evaluate(a0, ya, u, 1);
        memcpy(f0, ev.fa, sizeof f0);
        memcpy(M_alg, ev.g_y, sizeof M_alg);
        if (lu_factor(NALG, M_alg, piv_alg)) return 0;
        memcpy(X, ev.g_a, sizeof X);
        lu_solve(NALG, M_alg, piv_alg, X, NA);                      /* g_y^-1 g_a */
        for (int i = 0; i < NA; i++)
            for (int j = 0; j < NA; j++) {
                pk_real s = ev.fa_a[i * NA + j];
                for (int k = 0; k < NALG; k++) s -= ev.fa_y[i * NALG + k] * X[k * NA + j];
                F0[i * NA + j] = s;
            }
    }
    residual(a, ya, a0, f0, u, h, th, 1);
    for (int it = 0; it < 30; it++) {
        int fin;
        pk_real n = maxabs(rz, NZ, &fin);
        if (!fin) break;
        if (n <= PK_TOL) {
            pk_st.newton_it += it;
            if (lu_factor(NZ, Jz, piv_z)) break;
            memset(Bz, 0, sizeof Bz);
            for (int i = 0; i < NA; i++)
                for (int j = 0; j < NA; j++) Bz[i * NA + j] = (i == j) + h * (1 - th) * F0[i * NA + j];
            lu_solve(NZ, Jz, piv_z, Bz, NA);
            memcpy(Fs, Bz, NA * NA * sizeof(pk_real));
            memcpy(a1, a, sizeof a);
            memcpy(ya1, ya, sizeof ya);
            return 1;
        }
        if (lu_factor(NZ, Jz, piv_z)) break;
        for (int i = 0; i < NZ; i++) dz[i] = -rz[i];
        lu_solve(NZ, Jz, piv_z, dz, 1);
        pk_real s = 1;
        int found = 0;
        while (s > 1e-6) {
            for (int i = 0; i < NA; i++) at[i] = a[i] + s * dz[i];
            for (int i = 0; i < NALG; i++) yt[i] = ya[i] + s * dz[NA + i];
            residual(at, yt, a0, f0, u, h, th, 0);
            pk_real n1 = maxabs(rz, NZ, &fin);
            if (fin && n1 < (1 - 0.1 * s) * n) { found = 1; break; }
            s /= 2;
        }
        if (!found) break;
        for (int i = 0; i < NA; i++) a[i] += s * dz[i];
        for (int i = 0; i < NALG; i++) ya[i] += s * dz[NA + i];
        residual(a, ya, a0, f0, u, h, th, 1);
    }
    return 0;
}

/* charge-conserving step for where the full one fails (PODROM.fallback): a1 and F = d a1 / d a */
static void fallback(const pk_real *a, double T_C, double I, pk_real dt, pk_real *a1, pk_real *F)
{
    static pk_real M[PK_NA_N * PK_NA_N], B[PK_NA_N * PK_NA_N];
    static int pv[PK_NA_N];
    inp u = inputs(T_C, I);
    memcpy(a1, a, NA * sizeof(pk_real));
    memset(F, 0, NA * NA * sizeof(pk_real));
    for (int i = 0; i < NA; i++) F[i * NA + i] = 1;
    for (int e = 0; e < 2; e++) {
        int nb = e ? PK_NA_P : PK_NA_N, off = e ? PK_NA_N : 0, nx = e ? PK_NXP : PK_NXN;
        const pk_real *K = e ? pk_K_p : pk_K_n, *k = e ? pk_k_p : pk_k_n, *Bt = e ? pk_Bt_p : pk_Bt_n;
        pk_real D = e ? u.Dp : u.Dn;
        pk_real j = (pk_real)((e ? -1.0 : 1.0) * I * (e ? pk_cj_p : pk_cj_n));
        pk_real rhs[PK_NA_N];
        for (int i = 0; i < nb; i++) {
            pk_real s = 0;
            for (int c = 0; c < nx; c++) s += Bt[i * nx + c];
            rhs[i] = a[off + i] + dt * (D * k[i] + s * j);
            for (int c = 0; c < nb; c++) {
                M[i * nb + c] = (i == c) - dt * D * K[i * nb + c];
                B[i * nb + c] = (i == c);
            }
        }
        lu_factor(nb, M, pv);
        lu_solve(nb, M, pv, rhs, 1);
        lu_solve(nb, M, pv, B, nb);
        for (int i = 0; i < nb; i++) {
            a1[off + i] = rhs[i];
            for (int c = 0; c < nb; c++) F[(off + i) * NA + off + c] = B[i * nb + c];
        }
    }
}

/* from (a, ya) over dt with the mean current I, the temperature linear from T0 to T1; each step halved recursively
   (up to 5 times) where Newton fails (PODROM.advance). Returns 0 on failure. */
static int advance(pk_real *a, pk_real *ya, double T0, double T1, double I, pk_real dt, pk_real th, pk_real *F)
{
    static pk_real Fs[NA * NA], tmp[NA * NA], a1[NA], ya1[NALG];
    struct { pk_real t0, h; int depth; } stack[16];
    int top = 0;
    memset(F, 0, NA * NA * sizeof(pk_real));
    for (int i = 0; i < NA; i++) F[i * NA + i] = 1;
    stack[top].t0 = 0; stack[top].h = dt; stack[top].depth = 0; top++;
    while (top) {
        top--;
        pk_real t0 = stack[top].t0, h = stack[top].h;
        int depth = stack[top].depth;
        double Ts = T0 + (T1 - T0) * (t0 + h) / dt;
        inp u = inputs(Ts, I);
        if (!step(a, ya, &u, h, th, a1, ya1, Fs)) {
            if (depth >= 5) return 0;
            pk_st.halved++;
            stack[top].t0 = t0 + h / 2; stack[top].h = h / 2; stack[top].depth = depth + 1; top++;
            stack[top].t0 = t0; stack[top].h = h / 2; stack[top].depth = depth + 1; top++;
            continue;
        }
        memcpy(a, a1, NA * sizeof(pk_real));
        memcpy(ya, ya1, NALG * sizeof(pk_real));
        for (int i = 0; i < NA; i++)
            for (int j = 0; j < NA; j++) {
                pk_real s = 0;
                for (int k = 0; k < NA; k++) s += Fs[i * NA + k] * F[k * NA + j];
                tmp[i * NA + j] = s;
            }
        memcpy(F, tmp, sizeof tmp);
    }
    return 1;
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* the filter                                                                                                       */
/* ---------------------------------------------------------------------------------------------------------------- */
static pk_real x[NA], P[NA * NA], ya_f[NALG];
static int n_meas;

const pk_real *pk_state(void) { return x; }
const pk_real *pk_cov(void) { return P; }

/* reconstructed stoichiometries in (0, 1) (surface extrapolation included), electrolyte above 1e-3 c_e0 */
static int admissible(const pk_real *a)
{
    const pk_real eps = 1e-4;
    for (int f = 0; f < 2; f++) {
        const field *F = &FLD[f];
        int nr = f ? PK_NRP : PK_NRN, nx = F->nn / nr;
        for (int ix = 0; ix < nx; ix++) {
            pk_real c[32];
            for (int r = 0; r < nr; r++) {
                int i = ix * nr + r;
                pk_real s = F->mean[i];
                for (int j = 0; j < F->nc; j++) s += F->modes[i * F->nc + j] * a[F->off + j];
                if (s <= eps || s >= 1 - eps) return 0;
                c[r] = s;
            }
            pk_real surf = 1.5 * c[nr - 1] - 0.5 * c[nr - 2];
            if (surf <= eps || surf >= 1 - eps) return 0;
        }
    }
    const field *F = &FLD[2];
    for (int i = 0; i < F->nn; i++) {
        pk_real s = F->mean[i];
        for (int j = 0; j < F->nc; j++) s += F->modes[i * F->nc + j] * a[F->off + j];
        if (!(s > 1e-3)) return 0;
    }
    return 1;
}

/* d(output)/da through the algebraic equations, o_a - o_y g_y^-1 g_a, from the last evaluation with jac */
static void output_gradient(const pk_real *o_a, const pk_real *o_y, pk_real *grad)
{
    static pk_real w[NALG];
    memcpy(M_alg, ev.g_y, sizeof M_alg);
    if (lu_factor(NALG, M_alg, piv_alg)) { for (int j = 0; j < NA; j++) grad[j] = NAN; return; }
    memcpy(w, o_y, sizeof w);
    lu_solve_t(NALG, M_alg, piv_alg, w);                              /* g_y^-T o_y */
    for (int j = 0; j < NA; j++) {
        pk_real s = o_a[j];
        for (int i = 0; i < NALG; i++) s -= w[i] * ev.g_a[i * NA + j];
        grad[j] = s;
    }
}

static void measure(const pk_real *xi, const pk_real *yi, const inp *u, pk_real *h, pk_real *H)
{
    static const pk_real *li_h[2] = {pk_li_h0, pk_li_h1};
    const pk_real li_c[2] = {pk_li_c0, pk_li_c1};
    evaluate(xi, yi, u, 1);
    output_gradient(ev.V_a, ev.V_y, H);
    h[0] = ev.o[PK_IV];
    for (int m = 1; m < n_meas; m++) {
        pk_real s = li_c[m - 1];
        for (int j = 0; j < NA; j++) { H[m * NA + j] = li_h[m - 1][j]; s += li_h[m - 1][j] * xi[j]; }
        h[m] = s;
    }
}

void pk_init(const double *x0, const double *P0diag, double T0, double I0)
{
    memset(&pk_st, 0, sizeof pk_st);
    n_meas = pk_li_sigma > 0 ? NM : 1;
    for (int i = 0; i < NA; i++) x[i] = (pk_real)x0[i];
    memset(P, 0, sizeof P);
    for (int i = 0; i < NA; i++) P[i * NA + i] = (pk_real)P0diag[i];
    inp u = inputs(T0, I0);
    if (!consistent(x, &u, 0, ya_f)) memcpy(ya_f, pk_ya_rest, sizeof ya_f);
}

void pk_sample(int k, double I_mean, double T_prev, double T_now, double I_meas, double V_meas, pk_out *out)
{
    static pk_real Fm[NA * NA], T1[NA * NA], a[NA], yadv[NALG], ym[NALG], yi[NALG], yn[NALG], xp[NA], xi[NA], xn[NA], dx[NA];
    static pk_real hm[NM], Hm[NM * NA], S[NM * NM], HP[NM * NA], Kg[NA * NM], nu[NM], r[NM], IKH[NA * NA];
    static int pv[NM];
    const pk_real dt = 10;
    double t0 = now();
    out->t_model = 0;
    out->V_pred = out->innov = out->nis = NAN;
    /* ---- prediction ---- */
    if (k > 0) {
        double tm = now();
        memcpy(a, x, sizeof a);
        memcpy(yadv, ya_f, sizeof yadv);             /* the potentials change only if the whole step succeeds */
        int ok = advance(a, yadv, T_prev, T_now, I_mean, dt, (pk_real)pk_theta, Fm);
        out->t_model = now() - tm;
        if (ok) memcpy(ya_f, yadv, sizeof ya_f);
        if (!ok) {                                   /* electrolyte run out: charge-conserving step */
            fallback(x, T_now, I_mean, dt, a, Fm);
            for (int i = CE_OFF; i < NA; i++) P[i * NA + i] += pk_p0[i] * (pk_real)pk_fb_inflation;
            pk_st.predict_fail++;
        }
        memcpy(x, a, sizeof x);
        for (int i = 0; i < NA; i++)                 /* P <- Fm P Fm^T + Q dt */
            for (int j = 0; j < NA; j++) {
                pk_real s = 0;
                for (int l = 0; l < NA; l++) s += Fm[i * NA + l] * P[l * NA + j];
                T1[i * NA + j] = s;
            }
        for (int i = 0; i < NA; i++)
            for (int j = 0; j < NA; j++) {
                pk_real s = 0;
                for (int l = 0; l < NA; l++) s += T1[i * NA + l] * Fm[j * NA + l];
                P[i * NA + j] = s;
            }
        for (int i = 0; i < NA; i++) P[i * NA + i] += pk_q_rate[i] * dt;
    }
    /* ---- update ---- */
    inp um = inputs(T_now, I_meas);
    const pk_real y_obs[3] = {(pk_real)V_meas, pk_li_ref0, pk_li_ref1};
    const pk_real Rd[3] = {(pk_real)(pk_sigma_v * pk_sigma_v), (pk_real)(pk_li_sigma * pk_li_ref0 * pk_li_sigma * pk_li_ref0),
                           (pk_real)(pk_li_sigma * pk_li_ref1 * pk_li_sigma * pk_li_ref1)};
    int m = n_meas;
    int have_ym = consistent(x, &um, ya_f, ym);
    if (have_ym) {
        memcpy(xp, x, sizeof xp); memcpy(xi, x, sizeof xi); memcpy(yi, ym, sizeof yi);
        for (int it = 0; it < PK_ITER; it++) {
            measure(xi, yi, &um, hm, Hm);
            for (int p = 0; p < m; p++)              /* HP = H P, S = H P H^T + R */
                for (int j = 0; j < NA; j++) {
                    pk_real s = 0;
                    for (int l = 0; l < NA; l++) s += Hm[p * NA + l] * P[l * NA + j];
                    HP[p * NA + j] = s;
                }
            for (int p = 0; p < m; p++)
                for (int q = 0; q < m; q++) {
                    pk_real s = 0;
                    for (int l = 0; l < NA; l++) s += HP[p * NA + l] * Hm[q * NA + l];
                    S[p * m + q] = s + (p == q ? Rd[p] : 0);
                }
            pk_real S00 = S[0];
            lu_factor(m, S, pv);
            memcpy(Kg, HP, m * NA * sizeof(pk_real));       /* Kg^T = S^-1 H P */
            lu_solve(m, S, pv, Kg, NA);
            for (int p = 0; p < m; p++) nu[p] = y_obs[p] - hm[p];
            if (it == 0) { out->V_pred = hm[0]; out->innov = nu[0]; out->nis = nu[0] * nu[0] / S00; }
            for (int p = 0; p < m; p++) {             /* r = nu - H (xp - xi) */
                pk_real s = nu[p];
                for (int l = 0; l < NA; l++) s -= Hm[p * NA + l] * (xp[l] - xi[l]);
                r[p] = s;
            }
            for (int j = 0; j < NA; j++) {
                pk_real s = 0;
                for (int p = 0; p < m; p++) s += Kg[p * NA + j] * r[p];
                dx[j] = s;
            }
            pk_real s = 1;
            for (;;) {
                for (int j = 0; j < NA; j++) xn[j] = xp[j] + s * dx[j];
                if (s <= 1e-3 || admissible(xn)) break;
                s /= 2;
            }
            if (s < 1) pk_st.guard++;
            for (int j = 0; j < NA; j++) xn[j] = xp[j] + s * dx[j];
            if (it == 0 && nu[0] * nu[0] <= pk_gate * pk_gate * S00) { memcpy(xi, xn, sizeof xi); break; }
            pk_real dmax = 0;
            for (int j = 0; j < NA; j++) if (fabs(xn[j] - xi[j]) > dmax) dmax = fabs(xn[j] - xi[j]);
            if (dmax < 1e-6) { memcpy(xi, xn, sizeof xi); break; }
            if (!consistent(xn, &um, yi, yn)) break;
            pk_st.iterated++;
            memcpy(xi, xn, sizeof xi); memcpy(yi, yn, sizeof yi);
        }
        memcpy(x, xi, sizeof x);
        /* Joseph form: P <- (I - K H) P (I - K H)^T + K R K^T */
        for (int i = 0; i < NA; i++)
            for (int j = 0; j < NA; j++) {
                pk_real s = (i == j);
                for (int p = 0; p < m; p++) s -= Kg[p * NA + i] * Hm[p * NA + j];
                IKH[i * NA + j] = s;
            }
        for (int i = 0; i < NA; i++)
            for (int j = 0; j < NA; j++) {
                pk_real s = 0;
                for (int l = 0; l < NA; l++) s += IKH[i * NA + l] * P[l * NA + j];
                T1[i * NA + j] = s;
            }
        for (int i = 0; i < NA; i++)
            for (int j = 0; j < NA; j++) {
                pk_real s = 0;
                for (int l = 0; l < NA; l++) s += T1[i * NA + l] * IKH[j * NA + l];
                for (int p = 0; p < m; p++) s += Kg[p * NA + i] * Rd[p] * Kg[p * NA + j];
                P[i * NA + j] = s;
            }
    } else {
        pk_st.measure_fail++;
    }
    for (int i = 0; i < NA; i++)
        for (int j = i + 1; j < NA; j++) {
            pk_real s = 0.5 * (P[i * NA + j] + P[j * NA + i]);
            P[i * NA + j] = P[j * NA + i] = s;
        }
    /* ---- outputs ---- */
    double tl = now();
    out->ldp = out->ldp_sigma = NAN;
    if (consistent(x, &um, have_ym ? ym : ya_f, yn)) {
        static pk_real L[NA];
        memcpy(ya_f, yn, sizeof ya_f);
        evaluate(x, yn, &um, 1);
        output_gradient(ev.ldp_a, ev.ldp_y, L);
        pk_real q = 0;
        for (int i = 0; i < NA; i++)
            for (int j = 0; j < NA; j++) q += L[i] * P[i * NA + j] * L[j];
        out->ldp = ev.o[PK_ILDP];
        out->ldp_sigma = sqrt(q > 0 ? q : 0);
    } else {
        pk_st.ldp_fail++;
    }
    out->t_ldp = now() - tl;
    pk_real soc = pk_soc_c, q = 0;
    for (int i = 0; i < NA; i++) soc += pk_soc_g[i] * x[i];
    for (int i = 0; i < NA; i++)
        for (int j = 0; j < NA; j++) q += pk_soc_g[i] * P[i * NA + j] * pk_soc_g[j];
    out->soc = soc;
    out->soc_sigma = sqrt(q > 0 ? q : 0);
    out->t_total = now() - t0;
}

#ifdef PK_EXT_ALLOC
unsigned long pk_block_bytes(int block)
{
    switch (block) {
    case PK_BLOCK_NEWTON: return sizeof Jz + sizeof Bz;
    case PK_BLOCK_ALG: return sizeof M_alg;
    case PK_BLOCK_CASADI: return sizeof cw_w;
    case PK_BLOCK_EVAL: return sizeof ev;
    }
    return 0;
}

int pk_alloc(void *(*alloc)(unsigned long bytes, int block))
{
    char *nw = alloc(pk_block_bytes(PK_BLOCK_NEWTON), PK_BLOCK_NEWTON);
    Jz_p = (void *)nw;
    Bz_p = nw ? (void *)(nw + sizeof Jz) : 0;
    M_alg_p = alloc(pk_block_bytes(PK_BLOCK_ALG), PK_BLOCK_ALG);
    cw_w_p = alloc(pk_block_bytes(PK_BLOCK_CASADI), PK_BLOCK_CASADI);
    ev_p = alloc(pk_block_bytes(PK_BLOCK_EVAL), PK_BLOCK_EVAL);
    return nw && M_alg_p && cw_w_p && ev_p;
}
#endif

long pk_ram_bytes(void)
{
    return (long)(sizeof ev + sizeof cw_iw + sizeof cw_w + sizeof M_alg + sizeof Jz + sizeof rz + sizeof dz + sizeof Bz
                  + sizeof x + sizeof P + sizeof ya_f
                  + (3 * NA * NA + NALG * NA + 4 * NA + 2 * NALG)     /* step, advance */
                  * sizeof(pk_real)
                  + (2 * NA * NA + 3 * NALG + 6 * NA + NM * NA * 3 + NM * NM) * sizeof(pk_real)   /* pk_sample */
                  + 3 * NALG * sizeof(pk_real));                      /* consistent */
}
