#include "common/runtime.h"

#include <time.h>

volatile sig_atomic_t g_running = 1;

uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

uint64_t now_90k(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 90000ULL + ((uint64_t)ts.tv_nsec * 9ULL) / 100000ULL;
}
