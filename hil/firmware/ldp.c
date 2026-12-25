/*
 * ldp.c
 * =====
 * See ldp.h. Nothing board-specific here: the same file is compiled into the firmware and into the PC stand-in of
 * the board.
 */
#include "ldp.h"

#include <math.h>
#include <string.h>

#include "alg.h"
#ifndef LDP_SINGLE
#undef casadi_real                       /* the two generated headers name their real type alike */
#define casadi_real double
#include "algd.h"
#undef casadi_real
#define casadi_real float
#define G_EVAL algd_g
#define O_EVAL algd_o
#define G_SZ_W (algd_g_SZ_W > algd_o_SZ_W ? algd_g_SZ_W : algd_o_SZ_W)
#else
#define G_EVAL alg_g
#define O_EVAL alg_o
#define G_SZ_W (alg_g_SZ_W > alg_o_SZ_W ? alg_g_SZ_W : alg_o_SZ_W)
#endif

/* The residual of every equation is divided by the largest entry of its row of the Jacobian, so that it reads as
 * a potential [V] (the raw residuals carry coefficients of 1e5 to 1e6). */
#ifndef LDP_SINGLE
#ifndef LDP_TOL
#define LDP_TOL 1e-9           /* [V] largest scaled residual accepted as a solution */
#endif
#ifndef LDP_TOL_LOOSE
#define LDP_TOL_LOOSE 1e-7     /* [V] accepted when the iteration stalls */
#endif
#ifndef LDP_STEP
#define LDP_STEP 1e-9          /* [V] a Newton step below this is not worth another iteration */
#endif
#else
#ifndef LDP_TOL
#define LDP_TOL 2e-6f
#endif
#ifndef LDP_TOL_LOOSE
#define LDP_TOL_LOOSE 5e-5f
#endif
#ifndef LDP_STEP
#define LDP_STEP 1e-6f
#endif
#endif
#define LDP_ITERATIONS 80
#define LDP_RAMP 10            /* steps of the continuation in the current */
#define HUGE_F 3.0e38f

static uint32_t n_z, n_p, n_dv, nnz;
static const casadi_int *colind, *rowind;

static void shape(void)
{
    const casadi_int *s;
    if (n_z)
        return;
    s = alg_j_sparsity_out(1);                 /* rows, columns, colind[columns + 1], row[nnz] */
    n_z = (uint32_t)s[0];
    colind = s + 2;
    rowind = s + 2 + s[1] + 1;
    nnz = (uint32_t)colind[s[1]];
    n_p = (uint32_t)alg_j_sparsity_in(1)[0];
    n_dv = (uint32_t)alg_o_sparsity_out(0)[0];
}

uint32_t ldp_unknowns(void) { shape(); return n_z; }
uint32_t ldp_inputs(void) { shape(); return n_p; }
uint32_t ldp_profile(void) { shape(); return n_dv; }

int ldp_open(ldp_table *t, const void *blob, size_t bytes)
{
    const uint32_t *h = (const uint32_t *)blob;
    const float *f;
    size_t words;
    shape();
    if (bytes < 4u * (LDP_HEADER + 4u))
        return LDP_E_SIZE;
    if (h[0] != LDP_MAGIC)
        return LDP_E_MAGIC;
    if (h[1] != LDP_VERSION)
        return LDP_E_VERSION;
    t->n_coef = h[2];
    t->n_cs = h[3];
    t->n_ce = h[4];
    t->n_z = h[5];
    if (t->n_z != n_z || t->n_cs + t->n_ce + 2u != n_p || (t->n_cs & 1u))
        return LDP_E_SHAPE;
    words = LDP_HEADER + 4u + (size_t)(t->n_cs + t->n_ce) * (1u + t->n_coef) + t->n_ce + t->n_z;
    if (bytes != 4u * words)
        return LDP_E_SIZE;
    f = (const float *)(h + LDP_HEADER);
    t->eps = f[0];
    t->floor = f[1];
    t->t_ref = f[2];
    f += 4;
    t->b = f;
    f += t->n_cs + t->n_ce;
    t->A = f;
    f += (size_t)(t->n_cs + t->n_ce) * t->n_coef;
    t->ce_gain = f;
    f += t->n_ce;
    t->z0 = f;
    return LDP_OK;
}

/* the working memory: the reals of the residual first (8-byte alignment), then the floats, then the integers */
static uint32_t reals(void) { shape(); return (uint32_t)G_SZ_W + 3u * n_z + n_p; }
static uint32_t floats(void) { shape(); return (uint32_t)alg_j_SZ_W + n_z * n_z + 4u * n_z + n_p + nnz; }

uint32_t ldp_work_bytes(void)
{
    return (uint32_t)sizeof(ldp_real) * reals() + 4u * (floats() + (uint32_t)alg_j_SZ_IW + n_z);
}

void ldp_bind(ldp_work *k, void *mem)
{
    ldp_real *r = (ldp_real *)mem;
    float *f;
    shape();
    k->wr = r;
    r += G_SZ_W;
    k->g = r;
    r += n_z;
    k->g1 = r;
    r += n_z;
    k->z1 = r;
    r += n_z;
    k->p = r;
    r += n_p;
    f = (float *)r;
    k->w = f;
    f += alg_j_SZ_W;
    k->jac = f;
    f += n_z * n_z;
    k->dz = f;
    f += n_z;
    k->scale = f;
    f += n_z;
    k->zf = f;
    f += n_z;
    k->gf = f;
    f += n_z;
    k->pf = f;
    f += n_p;
    k->nz = f;
    f += nnz;
    k->iw = (int *)f;
    k->piv = k->iw + alg_j_SZ_IW;
}

static float clipf(float v, float lo, float hi)
{
    return v < lo ? lo : v > hi ? hi : v;
}

/* p from the scaled coefficients: see ldp.h and srcs/potentials.admissible */
static void inputs(const ldp_table *t, ldp_work *k, const float *y, float current, float temp_C)
{
    uint32_t i, j, n = t->n_cs + t->n_ce;
    const float *a = t->A;
    float *p = k->pf;
    for (i = 0; i < n; i++, a += t->n_coef) {
        float s = t->b[i];
        for (j = 0; j < t->n_coef; j++)
            s += a[j] * y[j];
        p[i] = s;
    }
    for (i = 0; i < t->n_cs; i += 2) {
        float prev = clipf(p[i], t->eps, 1.0f - t->eps), last = clipf(p[i + 1], t->eps, 1.0f - t->eps);
        float surface = clipf(1.5f * last - 0.5f * prev, t->eps, 1.0f - t->eps);
        p[i] = prev;
        p[i + 1] = (surface + 0.5f * prev) / 1.5f;
    }
    for (i = 0; i < t->n_ce; i++) {
        float c = p[t->n_cs + i];
        p[t->n_cs + i] = (c < t->floor ? t->floor : c) * t->ce_gain[i];
    }
    p[n] = (temp_C + 273.15f) / t->t_ref;
    p[n + 1] = current;
    for (i = 0; i < n_p; i++)
        k->p[i] = (ldp_real)p[i];
}

/* largest |g| / scale, or -1 when some entry is not finite */
static float norm(const ldp_work *k, const ldp_real *g)
{
    float m = 0.0f;
    uint32_t i;
    for (i = 0; i < n_z; i++) {
        float a = fabsf((float)g[i]) * k->scale[i];
        if (!(a <= HUGE_F))
            return -1.0f;
        if (a > m)
            m = a;
    }
    return m;
}

static float residual(ldp_work *k, const ldp_real *z, ldp_real *g)
{
    const ldp_real *arg[alg_j_SZ_ARG];
    ldp_real *res[alg_j_SZ_RES];
    arg[0] = z;
    arg[1] = k->p;
    res[0] = g;
    G_EVAL(arg, res, k->iw, k->wr, 0);
    return norm(k, g);
}

/* Jacobian at z in single precision, with the scale of every equation (1 / largest entry of its row), and the
 * residual g; returns the scaled norm of g, or -1 */
static float linearise(ldp_work *k, const ldp_real *z)
{
    const casadi_real *arg[alg_j_SZ_ARG];
    casadi_real *res[alg_j_SZ_RES];
    uint32_t i, c, n = n_z;
    float *a = k->jac;
    for (i = 0; i < n; i++)
        k->zf[i] = (float)z[i];
    arg[0] = k->zf;
    arg[1] = k->pf;
    res[0] = k->gf;
    res[1] = k->nz;
    alg_j(arg, res, k->iw, k->w, 0);
    memset(a, 0, sizeof(float) * n * n);
    memset(k->scale, 0, sizeof(float) * n);
    for (c = 0; c < n; c++)
        for (i = (uint32_t)colind[c]; i < (uint32_t)colind[c + 1]; i++) {
            uint32_t r = (uint32_t)rowind[i];
            float v = fabsf(k->nz[i]);
            a[r * n + c] = k->nz[i];
            if (!(v <= HUGE_F))
                return -1.0f;
            if (v > k->scale[r])
                k->scale[r] = v;
        }
    for (i = 0; i < n; i++) {
        if (!(k->scale[i] > 0.0f))
            return -1.0f;
        k->scale[i] = 1.0f / k->scale[i];
    }
#ifndef LDP_SINGLE
    return residual(k, z, k->g);
#else
    memcpy(k->g, k->gf, sizeof(float) * n);
    return norm(k, k->g);
#endif
}

/* Newton step dz from the residual and the Jacobian of linearise (dense LU with partial pivoting, in single
 * precision, which destroys the Jacobian); 0 when the matrix is singular */
static int step(ldp_work *k)
{
    uint32_t i, j, c, n = n_z;
    float *a = k->jac;
    for (i = 0; i < n; i++)
        k->dz[i] = -(float)k->g[i];
    for (c = 0; c < n; c++) {
        uint32_t best = c;
        float big = fabsf(a[c * n + c]), d;
        for (i = c + 1; i < n; i++)
            if (fabsf(a[i * n + c]) > big) {
                big = fabsf(a[i * n + c]);
                best = i;
            }
        if (!(big > 0.0f) || !(big <= HUGE_F))
            return 0;
        if (best != c) {
            float *r0 = a + c * n, *r1 = a + best * n, v;
            for (j = c; j < n; j++) {
                v = r0[j];
                r0[j] = r1[j];
                r1[j] = v;
            }
            v = k->dz[c];
            k->dz[c] = k->dz[best];
            k->dz[best] = v;
        }
        d = 1.0f / a[c * n + c];
        for (i = c + 1; i < n; i++) {
            float m = a[i * n + c];
            if (m != 0.0f) {
                float *ri = a + i * n;
                const float *rc = a + c * n;
                m *= d;
                for (j = c + 1; j < n; j++)
                    ri[j] -= m * rc[j];
                k->dz[i] -= m * k->dz[c];
            }
        }
    }
    for (c = n; c-- > 0;) {
        float s = k->dz[c];
        const float *rc = a + c * n;
        for (j = c + 1; j < n; j++)
            s -= rc[j] * k->dz[j];
        k->dz[c] = s / rc[c];
    }
    return 1;
}

/* Newton iterations with a backtracking line search from z; 1 when they converge (z is then the solution) */
static int damped(ldp_work *k, ldp_real *z, uint32_t *iterations)
{
    uint32_t it, i;
    for (it = 0; it < LDP_ITERATIONS; it++) {
        float n = linearise(k, z), a = 1.0f, big = 0.0f, n1 = -1.0f;
        if (n < 0.0f)
            return 0;
        if (n <= (float)LDP_TOL)
            return 1;
        if (!step(k))
            return 0;
        (*iterations)++;
        for (i = 0; i < n_z; i++) {
            float d = fabsf(k->dz[i]);
            if (!(d <= HUGE_F))
                return 0;
            if (d > big)
                big = d;
        }
        while (a > 1e-5f) {
            for (i = 0; i < n_z; i++)
                k->z1[i] = z[i] + (ldp_real)(a * k->dz[i]);
            n1 = residual(k, k->z1, k->g1);
            if (n1 >= 0.0f && (n1 < (1.0f - 0.1f * a) * n || n1 <= (float)LDP_TOL))
                break;
            a *= 0.5f;
        }
        if (!(a > 1e-5f))                             /* no step lowers the residual: the resolution of the */
            return n <= (float)LDP_TOL_LOOSE;         /* arithmetic, or a point the iteration cannot leave */
        memcpy(z, k->z1, sizeof(ldp_real) * n_z);
        if (n1 <= (float)LDP_TOL || (big <= (float)LDP_STEP && n1 <= (float)LDP_TOL_LOOSE))
            return 1;
    }
    return 0;
}

static void rest(const ldp_table *t, ldp_real *z)
{
    uint32_t i;
    for (i = 0; i < n_z; i++)
        z[i] = (ldp_real)t->z0[i];
}

void ldp_rest(const ldp_table *t, ldp_real *z)
{
    shape();
    rest(t, z);
}

int ldp_solve(const ldp_table *t, ldp_work *k, const float *y, float current, float temp_C, ldp_real *z, float *dv,
              float *volt, uint32_t *iterations)
{
    const ldp_real *arg[alg_j_SZ_ARG];
    ldp_real *res[alg_j_SZ_RES], v = 0;
    int how = LDP_WARM;
    uint32_t i, r;
    shape();
    *iterations = 0;
    inputs(t, k, y, current, temp_C);
    if (!damped(k, z, iterations)) {
        how = LDP_REST;
        rest(t, z);
        if (!damped(k, z, iterations)) {
            how = LDP_CONTINUATION;
            rest(t, z);
            for (r = 0; r <= LDP_RAMP; r++) {
                k->p[n_p - 1] = (ldp_real)(current * (float)r / (float)LDP_RAMP);
                k->pf[n_p - 1] = (float)k->p[n_p - 1];
                if (!damped(k, z, iterations)) {
                    how = LDP_FAILED;
                    break;
                }
            }
            k->p[n_p - 1] = (ldp_real)current;
            k->pf[n_p - 1] = current;
        }
    }
    if (how == LDP_FAILED) {
        rest(t, z);
        return how;
    }
    arg[0] = z;
    arg[1] = k->p;
    res[0] = k->g1;                             /* the profile: n_dv <= n_z reals */
    res[1] = &v;
    O_EVAL(arg, res, k->iw, k->wr, 0);
    for (i = 0; i < n_dv; i++) {
        dv[i] = (float)k->g1[i];
        if (!(fabsf(dv[i]) <= HUGE_F))
            return LDP_FAILED;
    }
    *volt = (float)v;
    return how;
}
