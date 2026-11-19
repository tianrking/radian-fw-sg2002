/* Post-processing shared by several model families: NMS and classifier top-3. */
#include "core/ai/ai_detector.hpp"
#include "core/ai/ai_internal.h"

void run_nms(std::vector<DetBox> &cands, float nms_thresh, std::vector<DetBox> &out) {
    std::sort(cands.begin(), cands.end(), [](const DetBox &a, const DetBox &b) {
        return a.score > b.score;
    });
    std::vector<bool> suppressed(cands.size(), false);
    for (size_t i = 0; i < cands.size(); i++) {
        if (suppressed[i]) continue;
        out.push_back(cands[i]);
        if (out.size() >= 30) break;
        for (size_t j = i + 1; j < cands.size(); j++) {
            if (suppressed[j]) continue;
            if (cands[i].cls == cands[j].cls &&
                iou_rect((float)cands[i].x1, (float)cands[i].y1, (float)cands[i].x2, (float)cands[i].y2,
                         (float)cands[j].x1, (float)cands[j].y1, (float)cands[j].x2, (float)cands[j].y2) > nms_thresh) {
                suppressed[j] = true;
            }
        }
    }
}

void decode_classifier_top3(const HalTensor *o, int out_w, int out_h,
                                   const std::vector<std::string> &labels,
                                   std::vector<DetBox> &dets) {
    int n = (int)o->count;
    if (n <= 0) return;
    float max_v = -1e9f;
    std::vector<float> vals((size_t)n);
    for (int c = 0; c < n; c++) {
        vals[c] = read_tensor_val(o, (size_t)c);
        if (vals[c] > max_v) max_v = vals[c];
    }
    float exp_sum = 0.0f;
    for (int c = 0; c < n; c++) {
        vals[c] = expf(vals[c] - max_v);
        exp_sum += vals[c];
    }
    if (exp_sum <= 0.0f) return;

    int top_idx[3] = {-1, -1, -1};
    float top_prob[3] = {0.0f, 0.0f, 0.0f};
    for (int c = 0; c < n; c++) {
        float prob = vals[c] / exp_sum;
        for (int k = 0; k < 3; k++) {
            if (prob > top_prob[k]) {
                for (int m = 2; m > k; m--) {
                    top_prob[m] = top_prob[m - 1];
                    top_idx[m] = top_idx[m - 1];
                }
                top_prob[k] = prob;
                top_idx[k] = c;
                break;
            }
        }
    }

    for (int k = 0; k < 3; k++) {
        if (top_idx[k] < 0 || top_prob[k] < 0.12f) continue;
        int c = top_idx[k];
        DetBox box;
        box.cls = c;
        box.label = (c < (int)labels.size()) ? labels[c] : "marine";
        box.score = top_prob[k];
        box.x1 = out_w / 8;
        box.y1 = out_h / 8;
        box.x2 = (out_w * 7) / 8;
        box.y2 = (out_h * 7) / 8;
        dets.push_back(box);
    }
}
