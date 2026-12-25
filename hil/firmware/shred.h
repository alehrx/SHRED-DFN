/*
 * shred.h
 * =======
 * The trained observer in plain C: signal standardisation, the LSTM over the window of the last `lag` samples (or
 * in streaming, lag = 0), the decoder and the linear map from the POD coefficients to the state of charge.
 *
 * Nothing here is sized at compile time: the architecture (inputs, LSTM units and layers, lag, decoder widths,
 * outputs) and the weights are read from one binary model written by hil/export.py, so any network trained by
 * scripts/train.py runs on the same code.
 *
 * Model (little endian, 32-bit words):
 *   header   magic, version, dtype (0 = float32; version 2: bits 8-15 the decoder activation, 0 ReLU, 1 tanh,
 *            2 GELU), n_in, hidden, layers, lag, n_dec, n_out, n_coef, variance,
 *            pad (0 zero, 1 rest), n_soc, total words
 *   widths   output size of each of the n_dec decoder layers (the last is n_out)
 *   floats   mean[n_in], std[n_in]
 *            each LSTM layer: W[4 hidden][inputs + hidden] (input weights then recurrent weights on every row,
 *            gates in the PyTorch order i, f, g, o), b[4 hidden] (the two PyTorch biases summed)
 *            each decoder layer: W[out][in], b[out]; ReLU after every layer but the last
 *            soc_g[n_soc][n_coef], soc_c[n_soc]: soc = soc_g . y + soc_c
 *
 * The model is used in place (in flash or in RAM): it must stay valid and be aligned to 4 bytes.
 *
 * Staggered windows (stride > 1, window observers only): instead of reading the whole window from a zero state at
 * every estimate (lag LSTM steps), copies of the LSTM state start from zero every `stride` samples and each new
 * sample advances all of them by one step, about lag / stride + 1 steps per sample. The estimate at sample t uses
 * the copy that has read lag + r samples, r = (t - lag + 1) mod stride (copies start at the multiples of stride,
 * counted from the first sample; before it they read the window padding). stride = 1 is the exact window.
 * scripts/stagger.py gives the same outputs in PyTorch.
 */
#ifndef SHRED_H
#define SHRED_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SHRED_MAGIC      0x44524853u   /* 'SHRD' */
#define SHRED_VERSION    2u            /* 1 (ReLU only) is still read */
#define SHRED_HEADER     14u           /* words before the decoder widths */
#define SHRED_MAX_LAYERS 8
#define SHRED_MAX_DEC    8
#define SHRED_MAX_IN     16

enum { SHRED_OK = 0, SHRED_E_SIZE = -1, SHRED_E_MAGIC = -2, SHRED_E_VERSION = -3, SHRED_E_LIMIT = -4 };

typedef struct {
    uint32_t n_in, hidden, layers, lag, n_dec, n_out, n_coef, variance, pad, n_soc;
    uint32_t act;            /* decoder activation: 0 ReLU, 1 tanh, 2 GELU (erf) */
    uint32_t dec[SHRED_MAX_DEC];
    const float *mean, *std;
    const float *w[SHRED_MAX_LAYERS], *b[SHRED_MAX_LAYERS];
    const float *dw[SHRED_MAX_DEC], *db[SHRED_MAX_DEC];
    const float *soc_g, *soc_c;
    uint32_t weights;        /* stored network weights */
    uint32_t state_floats;   /* working memory of one observer, in floats */
} shred_model;

typedef struct {
    float *window, *h, *c, *gates, *a0, *a1;
    uint32_t head, count;
    uint32_t stride, chains, t;   /* staggered windows: stride, copies of the LSTM state, samples pushed */
    float *ch_h, *ch_c;           /* the copies, chains x layers x hidden each */
    float *ch_g;                  /* gates of the copies, chains x 4 hidden */
} shred_state;

/* Reads the model at `blob` (`bytes` long). Returns SHRED_OK or an error. */
int shred_open(shred_model *m, const void *blob, size_t bytes);

/* Runs job(arg, i, worker) for i = 0 .. n-1, split over at most two workers (worker 0 or 1), and returns when all
 * are done. */
typedef void (*shred_job)(void *arg, uint32_t i, uint32_t worker);
typedef void (*shred_pfor)(shred_job job, void *arg, uint32_t n);

/* Spreads the copies of the LSTM state of staggered windows over the workers of pfor (NULL: one at a time). */
void shred_parallel(shred_pfor pfor);

/* Working memory of one observer with windows staggered by `stride` (1: the exact window, m->state_floats). */
uint32_t shred_state_floats(const shred_model *m, uint32_t stride);

/* Gives the observer its working memory, shred_state_floats(m, stride) floats, and resets it. stride is ignored
 * by a streaming observer (lag 0). */
void shred_bind(const shred_model *m, shred_state *s, float *mem, uint32_t stride);

/* A new trajectory: empty window, zero LSTM state. */
void shred_reset(const shred_model *m, shred_state *s);

/* One new sample of the n_in signals, in physical units (the first one is the current). */
void shred_push(const shred_model *m, shred_state *s, const float *u);

/* The estimate at the last sample: y[n_out] network outputs (scaled POD coefficients, then their log-variance
 * when the network has a variance head), soc[n_soc] and its variance soc_var[n_soc] (zero without a variance
 * head). soc and soc_var may be NULL. */
void shred_estimate(const shred_model *m, shred_state *s, float *y, float *soc, float *soc_var);

#ifdef __cplusplus
}
#endif

#endif
