/*
 * board_main.cpp
 * ==============
 * The POD-EKF on the Seeed XIAO ESP32-S3: the board runs the filter on the test stored in its flash
 * (gen/pk_test.h) and reports every sample to the PC over the USB serial port (hil/podekf_board.py run). All the
 * work is in pk_board.c and podekf.c; this file only gives them the serial port, the clock and the memory.
 *
 * The filter is in double precision, which the ESP32-S3 computes in software. Its four large work blocks do not all
 * fit the internal RAM: each goes to the internal RAM if it fits, otherwise to the PSRAM (pk_board.h).
 *
 * Build and flash: hil/podekf_board.py build, then flash --port COMn (PlatformIO, platformio.ini next to this file).
 */
#include <Arduino.h>
#include "esp_heap_caps.h"

extern "C" {
#include "podekf.h"
#include "pk_board.h"
}

SET_LOOP_TASK_STACK_SIZE(32 * 1024);

static int boot_reason;

static void io_write(const char *line) {
  /* The USB serial port of this core (2.0) can hold the end of what was written until the board writes again: a
   * zero byte follows every line and pushes it out. The PC skips zero bytes (hil/podekf_board.py). */
  Serial.print(line);
  Serial.flush();
  Serial.write((uint8_t)0);
  Serial.flush();
}

static double io_clock(void) {
  return 1e-6 * (double)esp_timer_get_time();
}

static void *io_alloc(unsigned long bytes, int internal) {
  return heap_caps_aligned_alloc(8, bytes, (internal ? MALLOC_CAP_INTERNAL : MALLOC_CAP_SPIRAM) | MALLOC_CAP_8BIT);
}

static void io_release(void *p) {
  heap_caps_free(p);
}

static unsigned long io_largest_internal(void) {
  return (unsigned long)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
}

static int io_stop(void) {              /* the PC sends 'x' to stop a run */
  while (Serial.available()) {
    if (Serial.read() == 'x') return 1;
  }
  return 0;
}

static void io_info(char *buf, int n) {
  snprintf(buf, n, "board=XIAO_ESP32S3 cpu_mhz=%u free_internal=%u largest_internal=%u free_psram=%u stack_free=%u "
           "reset=%d up_s=%lu",
           (unsigned)getCpuFrequencyMhz(), (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM), (unsigned)uxTaskGetStackHighWaterMark(NULL),
           boot_reason, (unsigned long)(millis() / 1000));
}

static const pk_board_io io = { io_write, io_clock, io_alloc, io_release, io_largest_internal, io_stop, io_info };
static char cmd[64];
static unsigned len;

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(2000);
  boot_reason = (int)esp_reset_reason();
}

void loop() {
  if (!Serial.available()) {
    delay(1);
    return;
  }
  int c = Serial.read();
  if (c == 0) {                         /* the PC asks for what the port may still hold */
    Serial.write((uint8_t)0);
    Serial.flush();
  } else if (c == '\n' || c == '\r') {
    cmd[len] = 0;
    if (len) pk_board_command(cmd, &io);
    len = 0;
  } else if (len + 1 < sizeof cmd) {
    cmd[len++] = (char)c;
  }
}
