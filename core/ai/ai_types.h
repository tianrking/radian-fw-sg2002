#pragma once
/* Detection results, as produced by AiDetector and serialised to the app (protocol/PROTOCOL.md). */
#include <stdint.h>
#include <string>
#include <vector>

struct KeyPoint {
    int x = 0;
    int y = 0;
    float score = 0.0f;
};

struct DetBox {
    int cls = 0;
    std::string label;
    float score = 0.0f;
    int x1 = 0;
    int y1 = 0;
    int x2 = 0;
    int y2 = 0;
    int anchor_idx = -1;
    int gx = 0;
    int gy = 0;
    int stride = 0;
    std::vector<KeyPoint> kps;

    /* Open-vocabulary (model "clip") results only; every other model leaves the defaults,
     * and the fields are then omitted from the JSON. */
    float sim = -1.0f; /* text-to-image cosine similarity, < 0 = not reported */
    std::string map;   /* "<cols>x<rows>:<one hex level per cell>", empty = not reported */
};

struct SegMask {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> grid;
};
