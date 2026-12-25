/*
 * main_board_pc.c
 * ===============
 * The board program of pk_board.c on the PC, with the commands on the standard input and the replies on the standard
 * output: it checks the program and the PC side (hil/podekf_board.py run --pc) without a board. Every block is
 * "internal" here.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pk_board.h"

#ifdef _WIN32
#include <windows.h>
static double clock_s(void)
{
    static LARGE_INTEGER f;
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
static double clock_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
#endif

static void io_write(const char *line) { fputs(line, stdout); fflush(stdout); }
static void *io_alloc(unsigned long bytes, int internal) { (void)internal; return malloc(bytes); }
static void io_release(void *p) { free(p); }
static unsigned long io_largest_internal(void) { return 1UL << 30; }
static void io_info(char *buf, int n) { snprintf(buf, n, "board=PC"); }

int main(void)
{
    static const pk_board_io io = {io_write, clock_s, io_alloc, io_release, io_largest_internal, 0, io_info};
    char cmd[64];
    while (fgets(cmd, sizeof cmd, stdin)) {
        if (cmd[0] == 'q') break;
        pk_board_command(cmd, &io);
    }
    return 0;
}
