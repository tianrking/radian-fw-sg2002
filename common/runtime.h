#pragma once
/* Process-wide run flag and monotonic clocks. Shared by core and platform code. */
#include <signal.h>
#include <stdint.h>

extern volatile sig_atomic_t g_running; /* cleared by SIGINT / SIGTERM */

uint64_t now_ms(void);  /* CLOCK_MONOTONIC in milliseconds */
uint64_t now_90k(void); /* CLOCK_MONOTONIC in 90 kHz MPEG-TS ticks */
