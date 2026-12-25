/*
 * shred.c
 * =======
 * See shred.h. Plain C99 and single precision only, so the same file runs on the microcontroller and on the PC.
 *
 * The weights are read row by row in the order they are stored, one pass per LSTM step: with the model in flash
 * the reads are sequential.
 *
 * SHRED_DOT can be defined at compile time as the name of a function float f(const float *a, const float *b,
 * uint32_t n) that replaces the scalar product (for example a vectorised one of the microcontroller vendor).
 *
 * Staggered windows advance all the copies of the LSTM state together, row by row of the weights: each row is read
 * once per sample and used for every copy while it sits in the cache, so with the weights in PSRAM or flash the
 * memory traffic does not grow with the number of copies. shred_parallel() lets the firmware split the copies over
 * two cores.
 */
#include "shred.h"

#include <math.h>
#include <string.h>

#ifdef SHRED_DOT
float SHRED_DOT(const float *a, const float *b, uint32_t n);
#else
#define SHRED_DOT shred_dot
static float shred_dot(const float *a, const float *b, uint32_t n)
{
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; i++)
        s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}
#endif

static shred_pfor parallel_for;

void shred_parallel(shred_pfor pfor)
{
    parallel_for = pfor;
}

static float sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

int shred_open(shred_model *m, const void *blob, size_t bytes)
{
    const uint32_t *w = (const uint32_t *)blob;
    const float *f;
    uint64_t words;
    uint32_t i, n, width;

    if (((uintptr_t)blob & 3u) || (bytes & 3u) || bytes < 4u * SHRED_HEADER)
        return SHRED_E_SIZE;
    if (w[0] != SHRED_MAGIC)
        return SHRED_E_MAGIC;
    if ((w[1] != 1u && w[1] != SHRED_VERSION) || (w[2] & 0xffu) != 0u || (w[1] == 1u && w[2] != 0u)
            || (w[2] >> 8) > 2u)
        return SHRED_E_VERSION;

    memset(m, 0, sizeof *m);
    m->act = w[2] >> 8;
    m->n_in = w[3];
    m->hidden = w[4];
    m->layers = w[5];
    m->lag = w[6];
    m->n_dec = w[7];
    m->n_out = w[8];
    m->n_coef = w[9];
    m->variance = w[10];
    m->pad = w[11];
    m->n_soc = w[12];
    if (m->n_in == 0 || m->n_in > SHRED_MAX_IN || m->hidden == 0 || m->hidden > 4096u
            || m->layers == 0 || m->layers > SHRED_MAX_LAYERS || m->lag > 100000u
            || m->n_dec == 0 || m->n_dec > SHRED_MAX_DEC || m->n_out == 0 || m->n_out > 65536u
            || m->variance > 1u || m->pad > 1u || m->n_soc > 16u
            || m->n_out != (m->variance ? 2u : 1u) * m->n_coef)
        return SHRED_E_LIMIT;
    if (bytes < 4u * (SHRED_HEADER + m->n_dec))
        return SHRED_E_SIZE;

    /* size of the model from its header, before any pointer is trusted */
    words = SHRED_HEADER + m->n_dec + 2u * m->n_in;
    n = m->n_in;
    for (i = 0; i < m->layers; i++) {
        words += 4ull * m->hidden * (n + m->hidden + 1u);
        n = m->hidden;
    }
    width = m->hidden;
    for (i = 0; i < m->n_dec; i++) {
        m->dec[i] = w[SHRED_HEADER + i];
        if (m->dec[i] == 0 || m->dec[i] > 65536u)
            return SHRED_E_LIMIT;
        words += (uint64_t)m->dec[i] * (n + 1u);
        n = m->dec[i];
        if (n > width)
            width = n;
    }
    if (n != m->n_out)
        return SHRED_E_LIMIT;
    words += (uint64_t)m->n_soc * (m->n_coef + 1u);
    if (words != w[13] || words * 4u != bytes)
        return SHRED_E_SIZE;

    f = (const float *)(w + SHRED_HEADER + m->n_dec);
    m->mean = f;
    f += m->n_in;
    m->std = f;
    f += m->n_in;
    n = m->n_in;
    for (i = 0; i < m->layers; i++) {
        m->w[i] = f;
        f += (size_t)4 * m->hidden * (n + m->hidden);
        m->b[i] = f;
        f += (size_t)4 * m->hidden;
        m->weights += 4u * m->hidden * (n + m->hidden + 1u);
        n = m->hidden;
    }
    for (i = 0; i < m->n_dec; i++) {
        m->dw[i] = f;
        f += (size_t)m->dec[i] * n;
        m->db[i] = f;
        f += m->dec[i];
        m->weights += m->dec[i] * (n + 1u);
        n = m->dec[i];
    }
    m->soc_g = f;
    f += (size_t)m->n_soc * m->n_coef;
    m->soc_c = f;

    m->state_floats = m->lag * m->n_in + 2u * m->layers * m->hidden + 4u * m->hidden + 2u * width;
    return SHRED_OK;
}

uint32_t shred_state_floats(const shred_model *m, uint32_t stride)
{
    uint32_t n = m->state_floats;
    if (m->lag && stride > 1u)
        n += ((m->lag + stride - 2u) / stride + 1u) * (2u * m->layers + 4u) * m->hidden;
    return n;
}

void shred_bind(const shred_model *m, shred_state *s, float *mem, uint32_t stride)
{
    uint32_t i, width = m->hidden;
    for (i = 0; i < m->n_dec; i++)
        if (m->dec[i] > width)
            width = m->dec[i];
    s->window = mem;
    mem += m->lag * m->n_in;
    s->h = mem;
    mem += m->layers * m->hidden;
    s->c = mem;
    mem += m->layers * m->hidden;
    s->gates = mem;
    mem += 4u * m->hidden;
    s->a0 = mem;
    s->a1 = mem + width;
    mem += 2u * width;
    s->stride = m->lag && stride > 1u ? stride : 1u;
    s->chains = s->stride > 1u ? (m->lag + s->stride - 2u) / s->stride + 1u : 0u;
    s->ch_h = mem;
    mem += s->chains * m->layers * m->hidden;
    s->ch_c = mem;
    mem += s->chains * m->layers * m->hidden;
    s->ch_g = mem;
    shred_reset(m, s);
}

void shred_reset(const shred_model *m, shred_state *s)
{
    memset(s->window, 0, sizeof(float) * m->lag * m->n_in);
    memset(s->h, 0, sizeof(float) * m->layers * m->hidden);
    memset(s->c, 0, sizeof(float) * m->layers * m->hidden);
    memset(s->ch_h, 0, sizeof(float) * s->chains * m->layers * m->hidden);
    memset(s->ch_c, 0, sizeof(float) * s->chains * m->layers * m->hidden);
    s->head = 0;
    s->count = 0;
    s->t = 0;
}

/* One step of the stacked LSTM with state h, c (layers x hidden each) on the standardised sample x. */
static void lstm_step(const shred_model *m, float *g, float *h0, float *c0, const float *x)
{
    const uint32_t H = m->hidden;
    const float *in = x;
    uint32_t n = m->n_in, l, r, j;

    for (l = 0; l < m->layers; l++) {
        float *h = h0 + l * H, *c = c0 + l * H;
        const float *w = m->w[l], *b = m->b[l];
        for (r = 0; r < 4u * H; r++) {
            g[r] = b[r] + SHRED_DOT(w, in, n) + SHRED_DOT(w + n, h, H);
            w += n + H;
        }
        for (j = 0; j < H; j++) {
            c[j] = sigmoid(g[H + j]) * c[j] + sigmoid(g[j]) * tanhf(g[2u * H + j]);
            h[j] = sigmoid(g[3u * H + j]) * tanhf(c[j]);
        }
        in = h;
        n = H;
    }
}

/* What the window holds before the first sample, standardised; x is the first sample, standardised. */
static void padding(const shred_model *m, const float *x, float *p)
{
    uint32_t i;
    for (i = 0; i < m->n_in; i++)
        p[i] = !m->pad ? 0.0f : i ? x[i] : (0.0f - m->mean[0]) / m->std[0];
}

/* One step of the copies q0 .. q1-1 of the LSTM state on sample x, together: every row of the weights is applied to
 * all of them before the next row is read. Gates of copy q in g + q * 4 hidden. */
static void lstm_batch(const shred_model *m, float *g, float *h0, float *c0, const float *x, uint32_t q0, uint32_t q1)
{
    const uint32_t H = m->hidden, LH = m->layers * H;
    uint32_t n = m->n_in, l, r, j, q;

    for (l = 0; l < m->layers; l++) {
        const float *w = m->w[l], *b = m->b[l];
        for (r = 0; r < 4u * H; r++) {
            for (q = q0; q < q1; q++) {
                const float *in = l ? h0 + q * LH + (l - 1u) * H : x;
                g[q * 4u * H + r] = b[r] + SHRED_DOT(w, in, n) + SHRED_DOT(w + n, h0 + q * LH + l * H, H);
            }
            w += n + H;
        }
        for (q = q0; q < q1; q++) {
            float *gq = g + q * 4u * H, *h = h0 + q * LH + l * H, *c = c0 + q * LH + l * H;
            for (j = 0; j < H; j++) {
                c[j] = sigmoid(gq[H + j]) * c[j] + sigmoid(gq[j]) * tanhf(gq[2u * H + j]);
                h[j] = sigmoid(gq[3u * H + j]) * tanhf(c[j]);
            }
        }
        n = H;
    }
}

/* Half `part` (0 or 1) of the copies, for shred_parallel. */
struct chain_job {
    const shred_model *m;
    shred_state *s;
    const float *x;
};

static void chain_half(void *arg, uint32_t part, uint32_t worker)
{
    const struct chain_job *j = (const struct chain_job *)arg;
    const uint32_t N = j->s->chains, half = (N + 1u) / 2u;
    (void)worker;
    lstm_batch(j->m, j->s->ch_g, j->s->ch_h, j->s->ch_c, j->x, part ? half : 0u, part ? N : half);
}

/* Staggered windows: a new copy starts at every multiple of the stride, then every copy reads the sample. */
static void stagger_push(const shred_model *m, shred_state *s, const float *x)
{
    const uint32_t K = s->stride, N = s->chains, LH = m->layers * m->hidden;
    uint32_t k, j, q;

    if (s->t == 0) {
        /* the copies started at -k K (k = 1 .. N-1) have read k K samples of padding: one run over the padding
         * from a zero state, kept after every K steps; the copy started at -k K sits in place N - k */
        float p[SHRED_MAX_IN];
        padding(m, x, p);
        memset(s->h, 0, sizeof(float) * LH);
        memset(s->c, 0, sizeof(float) * LH);
        for (k = 1; k < N; k++) {
            for (j = 0; j < K; j++)
                lstm_step(m, s->gates, s->h, s->c, p);
            memcpy(s->ch_h + (N - k) * LH, s->h, sizeof(float) * LH);
            memcpy(s->ch_c + (N - k) * LH, s->c, sizeof(float) * LH);
        }
    }
    if (s->t % K == 0) {                     /* the copy that starts here replaces the oldest one */
        q = (s->t / K) % N;
        memset(s->ch_h + q * LH, 0, sizeof(float) * LH);
        memset(s->ch_c + q * LH, 0, sizeof(float) * LH);
    }
    if (parallel_for) {
        struct chain_job job;
        job.m = m;
        job.s = s;
        job.x = x;
        parallel_for(chain_half, &job, 2u);
    } else
        lstm_batch(m, s->ch_g, s->ch_h, s->ch_c, x, 0u, N);
    s->t++;
    s->count = 1;
}

void shred_push(const shred_model *m, shred_state *s, const float *u)
{
    float x[SHRED_MAX_IN];
    uint32_t i, j;

    for (i = 0; i < m->n_in; i++)
        x[i] = (u[i] - m->mean[i]) / m->std[i];
    if (m->lag == 0) {                       /* streaming: the LSTM carries its state */
        lstm_step(m, s->gates, s->h, s->c, x);
        s->count = 1;
        return;
    }
    if (s->stride > 1u) {
        stagger_push(m, s, x);
        return;
    }
    if (s->count == 0) {                     /* what the window holds before the first sample */
        float p[SHRED_MAX_IN];
        padding(m, x, p);
        for (j = 0; j < m->lag; j++)
            memcpy(s->window + j * m->n_in, p, sizeof(float) * m->n_in);
    }
    memcpy(s->window + s->head * m->n_in, x, sizeof(float) * m->n_in);
    s->head = (s->head + 1u) % m->lag;
    if (s->count < m->lag)
        s->count++;
}

void shred_estimate(const shred_model *m, shred_state *s, float *y, float *soc, float *soc_var)
{
    const float *in;
    float *out = s->a0;
    uint32_t n, i, j, r;

    in = s->h + (m->layers - 1u) * m->hidden;
    if (m->lag && s->stride > 1u) {          /* the copy that has read lag + r samples */
        const int32_t K = (int32_t)s->stride, N = (int32_t)s->chains, last = (int32_t)s->t - 1;
        int32_t r = (last - (int32_t)m->lag + 1) % K, start, q;
        if (r < 0)
            r += K;
        start = last - (int32_t)m->lag + 1 - r;          /* a multiple of the stride */
        q = (start / K) % N;
        if (q < 0)
            q += N;
        in = s->ch_h + ((uint32_t)q * m->layers + m->layers - 1u) * m->hidden;
    } else if (m->lag) {                     /* the whole window, oldest sample first, from a zero state */
        memset(s->h, 0, sizeof(float) * m->layers * m->hidden);
        memset(s->c, 0, sizeof(float) * m->layers * m->hidden);
        for (j = 0; j < m->lag; j++)
            lstm_step(m, s->gates, s->h, s->c, s->window + ((s->head + j) % m->lag) * m->n_in);
    }

    n = m->hidden;
    for (i = 0; i < m->n_dec; i++) {
        const float *w = m->dw[i], *b = m->db[i];
        out = (i & 1u) ? s->a1 : s->a0;
        for (r = 0; r < m->dec[i]; r++) {
            float v = b[r] + SHRED_DOT(w, in, n);
            if (i + 1u < m->n_dec)                       /* hidden layers: the activation of the decoder */
                v = m->act == 0u ? (v < 0.0f ? 0.0f : v)
                  : m->act == 1u ? tanhf(v)
                  : 0.5f * v * (1.0f + erff(v * 0.70710678f));
            out[r] = v;
            w += n;
        }
        in = out;
        n = m->dec[i];
    }
    memcpy(y, out, sizeof(float) * m->n_out);

    for (i = 0; i < m->n_soc; i++) {
        const float *g = m->soc_g + i * m->n_coef;
        if (soc)
            soc[i] = m->soc_c[i] + SHRED_DOT(g, y, m->n_coef);
        if (soc_var) {
            float v = 0.0f;
            if (m->variance)
                for (j = 0; j < m->n_coef; j++)
                    v += expf(y[m->n_coef + j]) * g[j] * g[j];
            soc_var[i] = v;
        }
    }
}
