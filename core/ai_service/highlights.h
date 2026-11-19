#pragma once
/* Rolling list of confident detections ("highlights"), reported by the HIGHLIGHTS command. */
#include <stdint.h>

struct HighlightItem {
    uint64_t ts_ms;
    char label[32];
    float score;
};
#define MAX_HIGHLIGHTS 64

extern HighlightItem g_highlights[MAX_HIGHLIGHTS]; /* guarded by g_ai_mtx */
extern int g_hl_count;                             /* guarded by g_ai_mtx */

void record_highlight(uint64_t ts_ms, const char *label, float score);
