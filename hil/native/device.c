/*
 * device.c
 * ========
 * Stand-in of the board on the PC: the same shred.c and link.c as the firmware, talking over standard input and
 * output instead of the USB serial port. hil/link.py builds it with gcc and runs it for `--port native`, to check
 * the C code and the protocol against PyTorch without the board.
 *
 * When hil/firmware/model_flash.h exists (hil/export.py --flash) its models are compiled in, as on the board.
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "link.h"

#if defined(__has_include)
#if __has_include("model_flash.h")
#include "model_flash.h"
#endif
#endif
#ifndef SHRED_FLASH_COUNT
#define SHRED_FLASH_COUNT 0
#endif

static int io_read(void *ctx, uint8_t *buf, uint32_t n)
{
    (void)ctx;
    return (int)fread(buf, 1, n, stdin);
}

static void io_write(void *ctx, const uint8_t *buf, uint32_t n)
{
    (void)ctx;
    fwrite(buf, 1, n, stdout);
}

static void io_flush(void *ctx)
{
    (void)ctx;
    fflush(stdout);
}

static uint32_t io_micros(void *ctx)
{
    struct timespec t;
    (void)ctx;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint32_t)((uint64_t)t.tv_sec * 1000000u + (uint64_t)t.tv_nsec / 1000u);
}

static void *io_alloc(void *ctx, uint32_t bytes, uint32_t where)
{
    (void)ctx;
    (void)where;
    return malloc(bytes);
}

static void io_release(void *ctx, void *p)
{
    (void)ctx;
    free(p);
}

static const void *io_flash(void *ctx, uint32_t index, uint32_t *bytes)
{
    (void)ctx;
#if SHRED_FLASH_COUNT > 0
    if (index < SHRED_FLASH_COUNT) {
        *bytes = shred_flash_bytes[index];
        return shred_flash_models[index];
    }
#else
    (void)index;
    (void)bytes;
#endif
    return NULL;
}

int main(void)
{
    static link_t k;
    link_io io = { io_read, io_write, io_flush, io_micros, io_alloc, io_release, io_flash, NULL };
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    link_init(&k, &io);
    while (link_poll(&k) == 0)
        ;
    return 0;
}
