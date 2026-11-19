#include "core/ai_service/highlights.h"

#include <stdio.h>
#include <string.h>
#include <string>

#include "common/paths.h"
#include "core/ai/ai_detector.hpp"
#include "core/app_state.h"

HighlightItem g_highlights[MAX_HIGHLIGHTS];
int g_hl_count = 0;

static void copy_utf8_safe(char *dst, size_t dst_sz, const char *src) {
    if (!dst || dst_sz == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = strnlen(src, dst_sz - 1);
    if (n == dst_sz - 1 && (unsigned char)src[n] >= 0x80) {
        while (n > 0 && ((unsigned char)src[n] & 0xC0) == 0x80) {
            n--;
        }
        if (n > 0 && (unsigned char)src[n - 1] >= 0xC0) {
            /* Check if leading byte at n-1 was truncated */
            unsigned char lead = (unsigned char)src[n - 1];
            size_t need = (lead >= 0xF0) ? 4 : ((lead >= 0xE0) ? 3 : ((lead >= 0xC0) ? 2 : 1));
            if (n - 1 + need > dst_sz - 1) n--;
        }
    }
    memcpy(dst, src, n);
    dst[n] = '\0';
}

void record_highlight(uint64_t ts_ms, const char *label, float score) {
    if (score < 0.55f || !label || !label[0]) return;
    char safe_lbl[32];
    copy_utf8_safe(safe_lbl, sizeof(safe_lbl), label);
    if (!safe_lbl[0]) return;

    pthread_mutex_lock(&g_ai_mtx);
    for (int i = g_hl_count - 1; i >= 0; i--) {
        if (strcmp(g_highlights[i].label, safe_lbl) == 0 && (ts_ms - g_highlights[i].ts_ms < 10000ULL)) {
            pthread_mutex_unlock(&g_ai_mtx);
            return;
        }
    }
    if (g_hl_count >= MAX_HIGHLIGHTS) {
        memmove(&g_highlights[0], &g_highlights[1], sizeof(HighlightItem) * (MAX_HIGHLIGHTS - 1));
        g_hl_count = MAX_HIGHLIGHTS - 1;
    }
    g_highlights[g_hl_count].ts_ms = ts_ms;
    snprintf(g_highlights[g_hl_count].label, 32, "%s", safe_lbl);
    g_highlights[g_hl_count].score = score;
    g_hl_count++;
    pthread_mutex_unlock(&g_ai_mtx);

    std::string esc = AiDetector::escape_json(safe_lbl);
    FILE *fp = fopen(OD_HIGHLIGHTS_PATH, "a");
    if (fp) {
        fprintf(fp, "{\"ts\":%llu,\"label\":\"%s\",\"score\":%.2f}\n",
                (unsigned long long)ts_ms, esc.c_str(), score);
        fclose(fp);
    }
    printf("[HIGHLIGHT] +%s (%.2f) @ %llums\n", safe_lbl, score, (unsigned long long)ts_ms);
    fflush(stdout);
}
