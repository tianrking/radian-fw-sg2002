/* Detection result -> JSON line pushed to the app (schema in protocol/PROTOCOL.md). */
#include "core/ai/ai_detector.hpp"
#include "core/ai/ai_internal.h"

std::string AiDetector::escape_json(const std::string &in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (size_t i = 0; i < in.size(); i++) {
        unsigned char c = (unsigned char)in[i];
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\b') out += "\\b";
        else if (c == '\f') out += "\\f";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char esc[8];
            snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
            out += esc;
        } else {
            out += (char)c;
        }
    }
    return out;
}

std::string AiDetector::to_json(uint64_t ts_ms, const char *model,
                                int out_w, int out_h, double infer_ms,
                                const std::vector<DetBox> &dets,
                                const SegMask *seg) {
    char buf[256];
    snprintf(buf, sizeof(buf),
             "{\"ts\":%llu,\"model\":\"%s\",\"w\":%d,\"h\":%d,\"infer_ms\":%.1f,\"dets\":[",
             (unsigned long long)ts_ms, model ? model : "yolo11n", out_w, out_h, infer_ms);
    std::string s(buf);
    for (size_t i = 0; i < dets.size(); i++) {
        const DetBox &d = dets[i];
        std::string esc_lbl = escape_json(d.label);
        snprintf(buf, sizeof(buf),
                 "%s{\"cls\":%d,\"label\":\"",
                 i > 0 ? "," : "", d.cls);
        s += buf;
        s += esc_lbl;
        snprintf(buf, sizeof(buf),
                 "\",\"score\":%.2f,\"x1\":%d,\"y1\":%d,\"x2\":%d,\"y2\":%d",
                 d.score, d.x1, d.y1, d.x2, d.y2);
        s += buf;
        if (!d.kps.empty()) {
            s += ",\"kps\":[";
            for (size_t k = 0; k < d.kps.size(); k++) {
                snprintf(buf, sizeof(buf), "%s[%d,%d,%.2f]",
                         k > 0 ? "," : "", d.kps[k].x, d.kps[k].y, d.kps[k].score);
                s += buf;
            }
            s += "]";
        }
        if (d.sim >= 0.0f) {
            snprintf(buf, sizeof(buf), ",\"sim\":%.3f", d.sim);
            s += buf;
        }
        if (!d.map.empty()) {
            s += ",\"map\":\"";
            s += escape_json(d.map);
            s += "\"";
        }
        s += "}";
    }
    s += "]";
    if (seg && seg->w > 0 && seg->h > 0 && seg->grid.size() == (size_t)(seg->w * seg->h)) {
        snprintf(buf, sizeof(buf), ",\"seg\":{\"w\":%d,\"h\":%d,\"rle\":[", seg->w, seg->h);
        s += buf;
        size_t n = seg->grid.size();
        size_t idx = 0;
        bool first_run = true;
        while (idx < n) {
            uint8_t val = seg->grid[idx];
            size_t run = 1;
            while (idx + run < n && seg->grid[idx + run] == val) run++;
            snprintf(buf, sizeof(buf), "%s%u,%zu", first_run ? "" : ",", (unsigned)val, run);
            s += buf;
            first_run = false;
            idx += run;
        }
        s += "]}";
    }
    s += "}\n";
    return s;
}
