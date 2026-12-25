/*
 * firmware.ino
 * ============
 * Hardware-in-the-loop firmware for the Seeed XIAO ESP32-S3: the board receives the models and, sample by sample,
 * current, voltage and temperature from the PC (hil/host.py) over the USB serial port, and returns the estimates.
 * All the work is in link.c (protocol) and shred.c (network); this file only gives them the serial port, the
 * clock and the memory of the board.
 *
 * Nothing depends on the network: its size is read from the model that the PC sends. A model goes to PSRAM or to
 * the internal RAM at run time; to read one from the flash instead, write hil/firmware/model_flash.h with
 *     python hil/export.py OKane2022 --flash 42
 * and compile again.
 *
 * Arduino IDE, board "XIAO_ESP32S3": USB CDC On Boot = Enabled, PSRAM = OPI PSRAM, and a partition scheme whose
 * application partition holds the compiled models (about 1.5 MB each for rom_L300).
 *
 * Speed options (compile-time, see platformio.ini):
 *   HIL_DSP        the scalar products of shred.c with dsps_dotprod_f32 of Espressif's ESP-DSP (vector unit of
 *                  the ESP32-S3); needs -DSHRED_DOT=shred_dot_dsp
 *   HIL_TWO_CORES  the copies of the LSTM state of staggered windows split over the two cores (the second half on
 *                  a task pinned to core 0)
 */
#include <Arduino.h>
#include "esp_heap_caps.h"

#include "link.h"

#ifndef HIL_BUILD
#define HIL_BUILD "default"
#endif

#if __has_include("model_flash.h")
#include "model_flash.h"
#endif
#ifndef SHRED_FLASH_COUNT
#define SHRED_FLASH_COUNT 0
#endif

#if HIL_DSP
#include "dsps_dotprod.h"
extern "C" float shred_dot_dsp(const float *a, const float *b, uint32_t n) {
  float r = 0.0f;
  dsps_dotprod_f32(a, b, &r, (int)n);
  return r;
}
#endif

#if HIL_TWO_CORES
static TaskHandle_t helper, caller;
static shred_job job_fn;
static void *job_arg;
static uint32_t job_n;

static void helper_task(void *) {          /* core 0: the second half of every job */
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    for (uint32_t i = job_n / 2; i < job_n; i++)
      job_fn(job_arg, i, 1);
    xTaskNotifyGive(caller);
  }
}

static void two_cores(shred_job fn, void *arg, uint32_t n) {
  job_fn = fn;
  job_arg = arg;
  job_n = n;
  caller = xTaskGetCurrentTaskHandle();
  xTaskNotifyGive(helper);
  for (uint32_t i = 0; i < n / 2; i++)
    fn(arg, i, 0);
  ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
}
#endif

static link_t hil;
static int boot_reason;   /* esp_reset_reason() at start-up, printed as text when the PC sends '?' */

static int io_read(void *, uint8_t *buf, uint32_t n) {
  return (int)Serial.readBytes(buf, n);
}

static void io_write(void *, const uint8_t *buf, uint32_t n) {
  Serial.write(buf, n);
}

static void io_flush(void *) {
  /* The USB serial port of this core (2.0) can hold the end of what was written until the board writes again: a
   * zero byte follows every flush and pushes it out. The PC skips zero bytes between replies (hil/link.py). */
  Serial.flush();
  Serial.write((uint8_t)0);
  Serial.flush();
}

static uint32_t io_micros(void *) {
  return (uint32_t)micros();
}

static void *io_alloc(void *, uint32_t bytes, uint32_t where) {
  return heap_caps_malloc(bytes, (where == LINK_PSRAM ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL) | MALLOC_CAP_8BIT);
}

static void io_release(void *, void *p) {
  heap_caps_free(p);
}

static const void *io_flash(void *, uint32_t index, uint32_t *bytes) {
#if SHRED_FLASH_COUNT > 0
  if (index < SHRED_FLASH_COUNT) {
    *bytes = shred_flash_bytes[index];
    return shred_flash_models[index];
  }
#endif
  return NULL;
}

void setup() {
  link_io io = { io_read, io_write, io_flush, io_micros, io_alloc, io_release, io_flash, NULL };
  Serial.setRxBufferSize(4096);
  Serial.begin(115200);
  Serial.setTimeout(2000);
  link_init(&hil, &io);
  boot_reason = (int)esp_reset_reason();
#if HIL_TWO_CORES
  xTaskCreatePinnedToCore(helper_task, "hil_helper", 4096, NULL, 5, &helper, 0);
  shred_parallel(two_cores);
#endif
}

void loop() {
  int b = Serial.available() ? Serial.peek() : -1;
  if (b == '?') {                       /* outside the protocol: why the board last started */
    Serial.read();
    Serial.printf("reset reason %d, up %lu s, build %s\n", boot_reason, (unsigned long)(millis() / 1000), HIL_BUILD);
  } else if (b == 0) {
    /* The USB serial port of this core (2.0) can hold the end of a reply until the board writes again; the PC
     * sends a zero byte when a reply stops halfway and the board answers with a zero byte, which the PC skips. */
    Serial.read();
    Serial.write((uint8_t)0);
  } else if (b >= 0)
    link_poll(&hil);
  else
    delay(1);
}
