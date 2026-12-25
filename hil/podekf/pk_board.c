/*
 * pk_board.c
 * ==========
 * See pk_board.h.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "podekf.h"
#include "pk_board.h"
#include "gen/pk_test.h"

#ifndef PK_EXT_ALLOC
#error "pk_board.c needs -DPK_EXT_ALLOC"
#endif

static const pk_board_io *io;
static void *blocks[PK_NBLOCKS];
static char want[PK_NBLOCKS + 1], got[PK_NBLOCKS + 1];
static char line[1400];

static void release_blocks(void)
{
    for (int b = 0; b < PK_NBLOCKS; b++) {
        if (blocks[b]) io->release(blocks[b]);
        blocks[b] = 0;
    }
}

static void *give(unsigned long bytes, int b)
{
    void *p = 0;
    got[b] = '-';
    if (want[b] == 'i' || (want[b] == 'a' && io->largest_internal() >= bytes + PK_BOARD_RESERVE)) {
        p = io->alloc(bytes, 1);
        if (p) got[b] = 'i';
    }
    if (!p && want[b] != 'i') {
        p = io->alloc(bytes, 0);
        if (p) got[b] = 'p';
    }
    blocks[b] = p;
    return p;
}

static void info(void)
{
    int n = snprintf(line, sizeof line, "I id=%s samples=%d na=%d real=%d ram=%ld blocks=%lu,%lu,%lu,%lu ", PK_TEST_ID,
                     PK_TEST_K, PK_TEST_NA, (int)sizeof(pk_real), pk_ram_bytes(), pk_block_bytes(0), pk_block_bytes(1),
                     pk_block_bytes(2), pk_block_bytes(3));
    if (io->info) io->info(line + n, (int)sizeof line - n - 2);
    strcat(line, "\n");
    io->write(line);
}

static void run(int n, const char *place)
{
    if (n <= 0 || n > PK_TEST_K) n = PK_TEST_K;
    for (int b = 0; b < PK_NBLOCKS; b++) {
        char c = place && strlen(place) == PK_NBLOCKS ? place[b] : 'a';
        want[b] = (c == 'i' || c == 'p') ? c : 'a';
    }
    want[PK_NBLOCKS] = got[PK_NBLOCKS] = 0;
    release_blocks();
    if (!pk_alloc(give)) {
        snprintf(line, sizeof line, "X no memory for the work blocks (asked %s, got %s)\n", want, got);
        io->write(line);
        release_blocks();
        return;
    }
    snprintf(line, sizeof line, "A place=%s asked=%s samples=%d largest_internal=%lu\n", got, want, n,
             io->largest_internal());
    io->write(line);
    pk_clock = io->clock;
    double t0 = io->clock();
    pk_init(pk_test_x0, pk_test_P0, pk_test_T[0], pk_test_Im[0]);
    snprintf(line, sizeof line, "B init_us=%.1f\n", 1e6 * (io->clock() - t0));
    io->write(line);
    int k;
    for (k = 0; k < n; k++) {
        pk_out o;
        if (io->stop && io->stop()) break;
        pk_sample(k, pk_test_I[k], k ? pk_test_T[k - 1] : pk_test_T[0], pk_test_T[k], pk_test_Im[k], pk_test_Vm[k], &o);
        int m = snprintf(line, sizeof line, "S %d %.1f %.1f %.1f %.17g %.17g %.17g %.17g %.17g %.17g", k,
                         1e6 * o.t_total, 1e6 * o.t_model, 1e6 * o.t_ldp, o.soc, o.soc_sigma, o.ldp, o.ldp_sigma,
                         o.V_pred, o.innov);
        const pk_real *x = pk_state();
        for (int i = 0; i < PK_TEST_NA; i++) m += snprintf(line + m, sizeof line - m, " %.17g", (double)x[i]);
        snprintf(line + m, sizeof line - m, "\n");
        io->write(line);
    }
    snprintf(line, sizeof line,
             "E samples=%d predict_fail=%d measure_fail=%d guard=%d ldp_fail=%d iterated=%d halved=%d steps=%d "
             "newton_it=%d\n", k, pk_st.predict_fail, pk_st.measure_fail, pk_st.guard, pk_st.ldp_fail, pk_st.iterated,
             pk_st.halved, pk_st.steps, pk_st.newton_it);
    io->write(line);
}

void pk_board_command(const char *cmd, const pk_board_io *the_io)
{
    io = the_io;
    while (*cmd == ' ') cmd++;
    if (*cmd == '?') {
        info();
    } else if (*cmd == 'r') {
        int n = 0;
        char place[16] = "";
        sscanf(cmd + 1, "%d %15s", &n, place);
        run(n, place);
    } else if (*cmd && *cmd != '\n' && *cmd != '\r') {
        io->write("X unknown command (? or r [n] [place])\n");
    }
}
