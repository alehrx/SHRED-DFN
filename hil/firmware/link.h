/*
 * link.h
 * ======
 * The device side of the hardware-in-the-loop test: it receives models and samples from the PC over a byte stream
 * (USB serial on the board, a pipe on the PC) and returns the estimates of every loaded model, the time each one
 * took and the state of charge of the ensemble. The PC side is hil/link.py.
 *
 * The device holds up to LINK_SLOTS models, each in RAM, in PSRAM or compiled into the flash. All of them read the
 * same samples; together they are the ensemble.
 *
 * Every command is  A5 5A <command> <payload>  and every reply  A5 5A <command> <status> <payload>;
 * numbers are little endian, 32 bits. When the status is not zero the payload is one detail word.
 *
 *   'P'                                   ->  magic, protocol version, slots, models compiled into the flash
 *   'M' slot, where, bytes, crc32         ->  'm' (ready); then the model in pieces of LINK_CHUNK bytes, each
 *                                             answered by one byte 06; then 'M' with weights, state floats, n_in,
 *                                             hidden, layers, lag, n_out, n_coef, n_soc, microseconds.
 *                                             where = LINK_FLASH: `bytes` is the index of the compiled model, no
 *                                             data follows, and the crc is checked against it.
 *   'U' slot                              ->  (the slot is emptied)
 *   'R'                                   ->  (a new trajectory for every model)
 *   'W' stride                            ->  working memory of all the loaded models, in floats: windows
 *                                             staggered by `stride` (1, the default: the exact window; see
 *                                             shred.h) for the models loaded and for those loaded later; it starts
 *                                             a new trajectory.
 *   'S' flags, n, n floats                ->  members; for each one: slot, microseconds, n_out, n_soc, y[n_out],
 *                                             soc[n_soc], soc_var[n_soc]; then n_soc and, for the ensemble,
 *                                             mean[n_soc], aleatoric variance[n_soc], epistemic variance[n_soc].
 *                                             flags bit 0 clear: the sample only enters the windows, no estimate
 *                                             (members = 0, n_soc = 0).
 *
 * Lithium deposition potential (ldp.h): the potentials of the DFN model from the last estimate of a member.
 *   'D' slot, where, bytes, crc32         ->  'd' (ready); then the table of the model in that slot (hil/ldp_export.py)
 *                                             in pieces, as for 'M'; then 'D' with unknowns, inputs, values of the
 *                                             profile, bytes of the working memory of the solver, where it is
 *                                             (LINK_RAM or LINK_PSRAM), microseconds. The table goes `where` says
 *                                             and so does, with the first table, the working memory of the solver
 *                                             (the other memory if it does not fit). On the board send the tables
 *                                             after the models and after 'W': the internal RAM is short, and a
 *                                             solver that takes it first leaves the serial port without buffers.
 *   'L' n, n floats (current [A, positive on discharge] at the sample time, cell temperature [C])
 *                                         ->  members; for each member with a table and an estimate: slot,
 *                                             microseconds, how it was solved (ldp.h), Newton iterations, n,
 *                                             terminal voltage [V], profile[n] [V] (solid minus electrolyte potential
 *                                             on the nodes of the negative electrode, the last next to the separator).
 */
#ifndef LINK_H
#define LINK_H

#include <stdint.h>

#include "ldp.h"
#include "shred.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LINK_VERSION 1u
#define LINK_SLOTS   4
#define LINK_MAX_OUT 256
#define LINK_MAX_SOC 8
#define LINK_CHUNK   1024u
#define LINK_OUT     1024u

enum { LINK_RAM = 0, LINK_PSRAM = 1, LINK_FLASH = 2 };
enum { LINK_OK = 0, LINK_E_ARG = 1, LINK_E_MEMORY = 2, LINK_E_CRC = 3, LINK_E_MODEL = 4, LINK_E_TIMEOUT = 5,
       LINK_E_COMMAND = 6, LINK_E_EMPTY = 7 };

typedef struct {
    int (*read)(void *ctx, uint8_t *buf, uint32_t n);            /* waits; fewer than n bytes on a timeout */
    void (*write)(void *ctx, const uint8_t *buf, uint32_t n);
    void (*flush)(void *ctx);
    uint32_t (*micros)(void *ctx);
    void *(*alloc)(void *ctx, uint32_t bytes, uint32_t where);   /* LINK_RAM or LINK_PSRAM; NULL when full */
    void (*release)(void *ctx, void *p);
    const void *(*flash)(void *ctx, uint32_t index, uint32_t *bytes);   /* compiled model, or NULL */
    void *ctx;
} link_io;

#define LINK_MAX_COEF 64
#define LINK_MAX_Z    256

typedef struct {
    shred_model model;
    shred_state state;
    void *blob;
    float *mem;
    uint32_t where, loaded;
    ldp_table table;             /* lithium deposition potential: the table, the last potentials (the next guess) */
    void *table_blob;
    ldp_real *z;
    float y[LINK_MAX_COEF];      /* scaled coefficients of the last estimate */
    uint32_t has_table, has_y;
} link_slot;

typedef struct {
    link_io io;
    link_slot slot[LINK_SLOTS];
    float y[LINK_MAX_OUT];
    uint8_t out[LINK_OUT];
    uint32_t used, stride;
    ldp_work work;               /* solver of the deposition potential, one for all the slots */
    void *work_mem;
    uint32_t work_where;
} link_t;

void link_init(link_t *k, const link_io *io);

/* Waits for one command and answers it. Returns -1 when nothing arrived (timeout or end of the stream). */
int link_poll(link_t *k);

#ifdef __cplusplus
}
#endif

#endif
