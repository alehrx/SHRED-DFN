/*
 * link.c
 * ======
 * See link.h. No board-specific call here: bytes, time and memory come through link_io, so the same file is
 * compiled into the firmware and into the PC stand-in of the board (hil/native/device.c).
 */
#include "link.h"

#include <string.h>

static uint32_t crc32_of(const uint8_t *p, uint32_t n)
{
    uint32_t c = 0xFFFFFFFFu;
    int k;
    while (n--) {
        c ^= *p++;
        for (k = 0; k < 8; k++)
            c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

static int get(link_t *k, void *p, uint32_t n)
{
    return k->io.read(k->io.ctx, (uint8_t *)p, n) == (int)n;
}

static void send(link_t *k)
{
    if (k->used)
        k->io.write(k->io.ctx, k->out, k->used);
    k->used = 0;
}

static void put(link_t *k, const void *p, uint32_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    while (n) {
        uint32_t room = LINK_OUT - k->used, m = n < room ? n : room;
        memcpy(k->out + k->used, b, m);
        k->used += m;
        b += m;
        n -= m;
        if (k->used == LINK_OUT)
            send(k);
    }
}

static void put32(link_t *k, uint32_t v)
{
    put(k, &v, 4);
}

static void begin(link_t *k, uint8_t cmd, uint8_t status)
{
    uint8_t h[4];
    h[0] = 0xA5;
    h[1] = 0x5A;
    h[2] = cmd;
    h[3] = status;
    put(k, h, 4);
}

static void end(link_t *k)
{
    send(k);
    k->io.flush(k->io.ctx);
}

static void fail(link_t *k, uint8_t cmd, uint8_t status, uint32_t detail)
{
    begin(k, cmd, status);
    put32(k, detail);
    end(k);
}

static void empty(link_t *k, uint32_t i)
{
    link_slot *s = &k->slot[i];
    if (s->blob && s->where != LINK_FLASH)
        k->io.release(k->io.ctx, s->blob);
    if (s->mem)
        k->io.release(k->io.ctx, s->mem);
    if (s->table_blob)
        k->io.release(k->io.ctx, s->table_blob);
    if (s->z)
        k->io.release(k->io.ctx, s->z);
    memset(s, 0, sizeof *s);
}

/* Receives `bytes` in pieces of LINK_CHUNK, each answered by one byte 06; 0 on a timeout (`done` bytes arrived). */
static int receive(link_t *k, void *blob, uint32_t bytes, uint32_t *done)
{
    for (*done = 0; *done < bytes;) {
        uint32_t n = bytes - *done < LINK_CHUNK ? bytes - *done : LINK_CHUNK;
        uint8_t ack = 0x06;
        if (!get(k, (uint8_t *)blob + *done, n))
            return 0;
        *done += n;
        k->io.write(k->io.ctx, &ack, 1);
        k->io.flush(k->io.ctx);
    }
    return 1;
}

/* a new trajectory for the deposition potential of slot s: no estimate yet, potentials of the cell at rest */
static void ldp_new(link_slot *s)
{
    s->has_y = 0;
    if (s->has_table)
        ldp_rest(&s->table, s->z);
}

/* Working memory of slot s for the current stride, in internal RAM if it fits; 0, or the bytes missing. */
static uint32_t bind(link_t *k, link_slot *s)
{
    uint32_t bytes = 4u * shred_state_floats(&s->model, k->stride);
    if (s->mem)
        k->io.release(k->io.ctx, s->mem);
    s->mem = (float *)k->io.alloc(k->io.ctx, bytes, LINK_RAM);
    if (!s->mem)
        s->mem = (float *)k->io.alloc(k->io.ctx, bytes, LINK_PSRAM);
    if (!s->mem)
        return bytes;
    shred_bind(&s->model, &s->state, s->mem, k->stride);
    return 0;
}

static void cmd_ping(link_t *k)
{
    uint32_t n = 0, bytes;
    while (k->io.flash(k->io.ctx, n, &bytes))
        n++;
    begin(k, 'P', LINK_OK);
    put32(k, SHRED_MAGIC);
    put32(k, LINK_VERSION);
    put32(k, LINK_SLOTS);
    put32(k, n);
    end(k);
}

static void cmd_model(link_t *k)
{
    uint32_t a[4], i, bytes, done, t0, code;
    link_slot *s;
    const shred_model *m;

    if (!get(k, a, 16)) {
        fail(k, 'M', LINK_E_TIMEOUT, 0);
        return;
    }
    if (a[0] >= LINK_SLOTS || a[1] > LINK_FLASH) {
        fail(k, 'M', LINK_E_ARG, 0);
        return;
    }
    empty(k, a[0]);
    s = &k->slot[a[0]];
    s->where = a[1];
    t0 = k->io.micros(k->io.ctx);

    if (a[1] == LINK_FLASH) {
        s->blob = (void *)k->io.flash(k->io.ctx, a[2], &bytes);
        if (!s->blob) {
            fail(k, 'M', LINK_E_ARG, 1);
            return;
        }
        begin(k, 'm', LINK_OK);
        end(k);
    } else {
        bytes = a[2];
        if (bytes == 0 || (bytes & 3u)) {
            fail(k, 'M', LINK_E_ARG, 2);
            return;
        }
        s->blob = k->io.alloc(k->io.ctx, bytes, a[1]);
        if (!s->blob) {
            fail(k, 'M', LINK_E_MEMORY, bytes);
            return;
        }
        begin(k, 'm', LINK_OK);
        end(k);
        if (!receive(k, s->blob, bytes, &done)) {
            empty(k, a[0]);
            fail(k, 'M', LINK_E_TIMEOUT, done);
            return;
        }
    }

    if (crc32_of((const uint8_t *)s->blob, bytes) != a[3]) {
        empty(k, a[0]);
        fail(k, 'M', LINK_E_CRC, 0);
        return;
    }
    code = (uint32_t)shred_open(&s->model, s->blob, bytes);
    m = &s->model;
    if (code == SHRED_OK && (m->n_out > LINK_MAX_OUT || m->n_soc > LINK_MAX_SOC))
        code = (uint32_t)SHRED_E_LIMIT;
    if (code != SHRED_OK) {
        empty(k, a[0]);
        fail(k, 'M', LINK_E_MODEL, code);
        return;
    }
    for (i = 0; i < LINK_SLOTS; i++)       /* one ensemble: the same signals and the same states of charge */
        if (k->slot[i].loaded && (k->slot[i].model.n_in != m->n_in || k->slot[i].model.n_soc != m->n_soc)) {
            empty(k, a[0]);
            fail(k, 'M', LINK_E_ARG, 3);
            return;
        }
    code = bind(k, s);
    if (code) {
        empty(k, a[0]);
        fail(k, 'M', LINK_E_MEMORY, code);
        return;
    }
    s->loaded = 1;

    begin(k, 'M', LINK_OK);
    put32(k, m->weights);
    put32(k, m->state_floats);
    put32(k, m->n_in);
    put32(k, m->hidden);
    put32(k, m->layers);
    put32(k, m->lag);
    put32(k, m->n_out);
    put32(k, m->n_coef);
    put32(k, m->n_soc);
    put32(k, k->io.micros(k->io.ctx) - t0);
    end(k);
}

static void cmd_unload(link_t *k)
{
    uint32_t i;
    if (!get(k, &i, 4)) {
        fail(k, 'U', LINK_E_TIMEOUT, 0);
        return;
    }
    if (i >= LINK_SLOTS) {
        fail(k, 'U', LINK_E_ARG, 0);
        return;
    }
    empty(k, i);
    begin(k, 'U', LINK_OK);
    end(k);
}

static void cmd_stride(link_t *k)
{
    uint32_t stride, i, code, floats = 0;
    if (!get(k, &stride, 4)) {
        fail(k, 'W', LINK_E_TIMEOUT, 0);
        return;
    }
    if (stride == 0) {
        fail(k, 'W', LINK_E_ARG, 0);
        return;
    }
    k->stride = stride;
    for (i = 0; i < LINK_SLOTS; i++)
        if (k->slot[i].loaded) {
            code = bind(k, &k->slot[i]);
            if (code) {
                empty(k, i);
                fail(k, 'W', LINK_E_MEMORY, code);
                return;
            }
            floats += shred_state_floats(&k->slot[i].model, stride);
            ldp_new(&k->slot[i]);
        }
    begin(k, 'W', LINK_OK);
    put32(k, floats);
    end(k);
}

static void cmd_table(link_t *k)
{
    uint32_t a[4], bytes, done, t0;
    link_slot *s;
    int code;

    if (!get(k, a, 16)) {
        fail(k, 'D', LINK_E_TIMEOUT, 0);
        return;
    }
    bytes = a[2];
    if (a[0] >= LINK_SLOTS || a[1] > LINK_PSRAM || bytes == 0 || (bytes & 3u)) {
        fail(k, 'D', LINK_E_ARG, 0);
        return;
    }
    s = &k->slot[a[0]];
    if (!s->loaded) {
        fail(k, 'D', LINK_E_EMPTY, 0);
        return;
    }
    t0 = k->io.micros(k->io.ctx);
    if (s->table_blob)
        k->io.release(k->io.ctx, s->table_blob);
    if (s->z)
        k->io.release(k->io.ctx, s->z);
    s->has_table = 0;
    s->z = NULL;
    s->table_blob = k->io.alloc(k->io.ctx, bytes, a[1]);
    if (!s->table_blob) {
        fail(k, 'D', LINK_E_MEMORY, bytes);
        return;
    }
    begin(k, 'd', LINK_OK);
    end(k);
    if (!receive(k, s->table_blob, bytes, &done)) {
        fail(k, 'D', LINK_E_TIMEOUT, done);
        return;
    }
    if (crc32_of((const uint8_t *)s->table_blob, bytes) != a[3]) {
        fail(k, 'D', LINK_E_CRC, 0);
        return;
    }
    code = ldp_open(&s->table, s->table_blob, bytes);
    if (code == LDP_OK && (s->table.n_coef > s->model.n_coef || s->table.n_coef > LINK_MAX_COEF
                           || ldp_unknowns() > LINK_MAX_Z))
        code = LDP_E_SHAPE;
    if (code != LDP_OK) {
        fail(k, 'D', LINK_E_MODEL, (uint32_t)code);
        return;
    }
    if (!k->work_mem) {                          /* the solver, where the first table asks for it (else the other) */
        k->work_where = a[1];
        k->work_mem = k->io.alloc(k->io.ctx, ldp_work_bytes(), a[1]);
        if (!k->work_mem) {
            k->work_where = a[1] == LINK_RAM ? LINK_PSRAM : LINK_RAM;
            k->work_mem = k->io.alloc(k->io.ctx, ldp_work_bytes(), k->work_where);
        }
        if (!k->work_mem) {
            fail(k, 'D', LINK_E_MEMORY, ldp_work_bytes());
            return;
        }
        ldp_bind(&k->work, k->work_mem);
    }
    s->z = (ldp_real *)k->io.alloc(k->io.ctx, (uint32_t)sizeof(ldp_real) * ldp_unknowns(), LINK_RAM);
    if (!s->z) {
        fail(k, 'D', LINK_E_MEMORY, (uint32_t)sizeof(ldp_real) * ldp_unknowns());
        return;
    }
    s->has_table = 1;
    ldp_new(s);

    begin(k, 'D', LINK_OK);
    put32(k, ldp_unknowns());
    put32(k, ldp_inputs());
    put32(k, ldp_profile());
    put32(k, ldp_work_bytes());
    put32(k, k->work_where);
    put32(k, k->io.micros(k->io.ctx) - t0);
    end(k);
}

static void cmd_ldp(link_t *k)
{
    uint32_t n, i, members = 0;
    float u[2], dv[LINK_MAX_Z];

    if (!get(k, &n, 4)) {
        fail(k, 'L', LINK_E_TIMEOUT, 0);
        return;
    }
    if (n != 2 || !get(k, u, 8)) {
        fail(k, 'L', n != 2 ? LINK_E_ARG : LINK_E_TIMEOUT, 0);
        return;
    }
    for (i = 0; i < LINK_SLOTS; i++)
        if (k->slot[i].loaded && k->slot[i].has_table && k->slot[i].has_y)
            members++;
    if (!members) {
        fail(k, 'L', LINK_E_EMPTY, 0);
        return;
    }
    begin(k, 'L', LINK_OK);
    put32(k, members);
    for (i = 0; i < LINK_SLOTS; i++) {
        link_slot *s = &k->slot[i];
        uint32_t t0, iterations = 0;
        float volt = 0.0f;
        int how;
        if (!(s->loaded && s->has_table && s->has_y))
            continue;
        t0 = k->io.micros(k->io.ctx);
        how = ldp_solve(&s->table, &k->work, s->y, u[0], u[1], s->z, dv, &volt, &iterations);
        t0 = k->io.micros(k->io.ctx) - t0;
        put32(k, i);
        put32(k, t0);
        put32(k, (uint32_t)how);
        put32(k, iterations);
        put32(k, ldp_profile());
        if (how == LDP_FAILED)
            memset(dv, 0, sizeof(float) * ldp_profile());
        put(k, &volt, 4);
        put(k, dv, 4u * ldp_profile());
    }
    end(k);
}

static void cmd_reset(link_t *k)
{
    uint32_t i;
    for (i = 0; i < LINK_SLOTS; i++)
        if (k->slot[i].loaded) {
            shred_reset(&k->slot[i].model, &k->slot[i].state);
            ldp_new(&k->slot[i]);
        }
    begin(k, 'R', LINK_OK);
    end(k);
}

static void cmd_sample(link_t *k)
{
    uint32_t a[2], i, e, members = 0, n_soc = 0;
    float u[SHRED_MAX_IN], soc[LINK_SLOTS][LINK_MAX_SOC], var[LINK_SLOTS][LINK_MAX_SOC];

    if (!get(k, a, 8)) {
        fail(k, 'S', LINK_E_TIMEOUT, 0);
        return;
    }
    if (a[1] == 0 || a[1] > SHRED_MAX_IN) {
        fail(k, 'S', LINK_E_ARG, 0);
        return;
    }
    if (!get(k, u, 4u * a[1])) {
        fail(k, 'S', LINK_E_TIMEOUT, 1);
        return;
    }
    for (i = 0; i < LINK_SLOTS; i++)
        if (k->slot[i].loaded) {
            if (k->slot[i].model.n_in != a[1]) {
                fail(k, 'S', LINK_E_ARG, 1);
                return;
            }
            members++;
        }
    if (!members) {
        fail(k, 'S', LINK_E_EMPTY, 0);
        return;
    }

    begin(k, 'S', LINK_OK);
    if (!(a[0] & 1u)) {                      /* the sample enters the windows, nothing is estimated */
        for (i = 0; i < LINK_SLOTS; i++)
            if (k->slot[i].loaded) {
                shred_push(&k->slot[i].model, &k->slot[i].state, u);
                k->slot[i].has_y = 0;
            }
        put32(k, 0);
        put32(k, 0);
        end(k);
        return;
    }

    put32(k, members);
    members = 0;
    for (i = 0; i < LINK_SLOTS; i++) {
        link_slot *s = &k->slot[i];
        uint32_t t0;
        if (!s->loaded)
            continue;
        t0 = k->io.micros(k->io.ctx);
        shred_push(&s->model, &s->state, u);
        shred_estimate(&s->model, &s->state, k->y, soc[members], var[members]);
        t0 = k->io.micros(k->io.ctx) - t0;
        if (s->model.n_coef <= LINK_MAX_COEF) {
            memcpy(s->y, k->y, sizeof(float) * s->model.n_coef);
            s->has_y = 1;
        }
        n_soc = s->model.n_soc;
        put32(k, i);
        put32(k, t0);
        put32(k, s->model.n_out);
        put32(k, n_soc);
        put(k, k->y, 4u * s->model.n_out);
        put(k, soc[members], 4u * n_soc);
        put(k, var[members], 4u * n_soc);
        members++;
    }

    /* the ensemble as an equal mixture of its members */
    put32(k, n_soc);
    for (e = 0; e < 3; e++) {
        uint32_t j;
        for (j = 0; j < n_soc; j++) {
            float mean = 0.0f, alea = 0.0f, epi = 0.0f, v;
            for (i = 0; i < members; i++) {
                mean += soc[i][j];
                alea += var[i][j];
            }
            mean /= (float)members;
            alea /= (float)members;
            for (i = 0; i < members; i++)
                epi += (soc[i][j] - mean) * (soc[i][j] - mean);
            epi /= (float)members;
            v = e == 0 ? mean : e == 1 ? alea : epi;
            put(k, &v, 4);
        }
    }
    end(k);
}

void link_init(link_t *k, const link_io *io)
{
    memset(k, 0, sizeof *k);
    k->io = *io;
    k->stride = 1;
}

int link_poll(link_t *k)
{
    uint8_t b;
    if (k->io.read(k->io.ctx, &b, 1) != 1)
        return -1;
    if (b != 0xA5)
        return 0;
    if (!get(k, &b, 1) || b != 0x5A)
        return 0;
    if (!get(k, &b, 1))
        return 0;
    switch (b) {
    case 'P': cmd_ping(k); break;
    case 'M': cmd_model(k); break;
    case 'U': cmd_unload(k); break;
    case 'R': cmd_reset(k); break;
    case 'W': cmd_stride(k); break;
    case 'S': cmd_sample(k); break;
    case 'D': cmd_table(k); break;
    case 'L': cmd_ldp(k); break;
    default: fail(k, b, LINK_E_COMMAND, b);
    }
    return 0;
}
