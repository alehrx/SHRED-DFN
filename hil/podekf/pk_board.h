/*
 * pk_board.h
 * ==========
 * The POD-EKF as a test program for a board: it runs the filter on the test stored in gen/pk_test.h (written by
 * hil/podekf_board.py header) and reports every sample as one line of text. Nothing here depends on the board: the
 * caller (board_main.cpp on the XIAO ESP32-S3, main_board_pc.c on the PC) gives the serial port, the clock and the
 * memory through pk_board_io. Needs -DPK_EXT_ALLOC.
 *
 * Commands, one per line:
 *     ?                   one line "I ..." with the test, the size of the four work blocks and the free memory
 *     r [n] [place]       run the first n samples (0 or nothing: all). place is four letters, one per work block
 *                         (podekf.h: step Jacobian, algebraic Jacobian, model work vector, model outputs):
 *                         i internal RAM, p external RAM, a internal if it fits (default aaaa)
 * Replies of a run:
 *     A place=iipp ...    where the four blocks went
 *     B init_us=...       time of pk_init
 *     S k t_total t_model t_ldp soc soc_sigma ldp ldp_sigma V_pred innov x[0] ... x[PK_NA-1]
 *                         one per sample, times in microseconds, the numbers with 17 significant digits
 *     E samples=... predict_fail=... ...      the counters of the filter, at the end
 *     X text              an error
 */
#ifndef PK_BOARD_H
#define PK_BOARD_H

typedef struct {
    void (*write)(const char *line);                    /* one line of text, newline included */
    double (*clock)(void);                              /* seconds */
    void *(*alloc)(unsigned long bytes, int internal);  /* 8-byte aligned memory, internal or external, or NULL */
    void (*release)(void *p);
    unsigned long (*largest_internal)(void);            /* largest block that alloc(.., 1) can give now */
    int (*stop)(void);                                  /* nonzero if the PC asked to stop the run */
    void (*info)(char *buf, int n);                     /* text about the board, appended to the "I" line */
} pk_board_io;

/* Internal RAM left free for the rest of the firmware when a block is placed with "a". */
#ifndef PK_BOARD_RESERVE
#define PK_BOARD_RESERVE (48UL * 1024)
#endif

void pk_board_command(const char *line, const pk_board_io *io);

#endif
