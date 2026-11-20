/* Two-stage pipelines: face -> emotion, palm -> hand landmarks + gesture, text det -> OCR. */
#include "core/ai/ai_detector.hpp"
#include "core/ai/ai_internal.h"

static const char *kEmotionLabels[7] = {
    "angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"
};

void run_emotion_stage2(HalNpuModel *model2,
                               int in2_w, int in2_h,
                               const uint8_t *rgb, int w, int h, int stride,
                               int out_w, int out_h,
                               std::vector<DetBox> &dets, double &infer_ms) {
    if (!model2 || in2_w <= 0 || in2_h <= 0 || dets.empty()) return;
    HalTensor *ins2 = model2->inputs;
    HalTensor *outs2 = model2->outputs;
    HalTensor *in2 = &ins2[0];
    HalTensor *out2 = &outs2[0];
    if (out2->count < 7) return;

    for (size_t i = 0; i < dets.size(); i++) {
        DetBox &d = dets[i];
        float cx = (float)(d.x1 + d.x2) * 0.5f;
        float cy = (float)(d.y1 + d.y2) * 0.5f;
        float side = (float)std::max(16, std::max(d.x2 - d.x1, d.y2 - d.y1));
        float x0 = cx - side * 0.5f;
        float y0 = cy - side * 0.5f;

        if (in2->fmt == HAL_FMT_FP32) {
            float *dst2 = (float *)in2->data;
            for (int py = 0; py < in2_h; py++) {
                float oy = y0 + ((float)py + 0.5f) * side / (float)in2_h;
                float sy = oy * (float)h / (float)out_h;
                for (int px = 0; px < in2_w; px++) {
                    float ox = x0 + ((float)px + 0.5f) * side / (float)in2_w;
                    float sx = ox * (float)w / (float)out_w;
                    if (sx < 0.0f || sx >= (float)w || sy < 0.0f || sy >= (float)h) {
                        dst2[py * in2_w + px] = 0.0f;
                    } else {
                        float pix[3];
                        sample_rgb_bilinear(rgb, w, h, stride, sx, sy, pix);
                        float gray = 0.299f * pix[0] + 0.587f * pix[1] + 0.114f * pix[2];
                        dst2[py * in2_w + px] = (gray - 127.5f) / 127.5f;
                    }
                }
            }
        } else if (in2->fmt == HAL_FMT_INT8) {
            int8_t *dst2 = (int8_t *)in2->data;
            float qscale = (in2->qscale > 0.0f) ? in2->qscale : 127.0f;
            for (int py = 0; py < in2_h; py++) {
                float oy = y0 + ((float)py + 0.5f) * side / (float)in2_h;
                float sy = oy * (float)h / (float)out_h;
                for (int px = 0; px < in2_w; px++) {
                    float ox = x0 + ((float)px + 0.5f) * side / (float)in2_w;
                    float sx = ox * (float)w / (float)out_w;
                    if (sx < 0.0f || sx >= (float)w || sy < 0.0f || sy >= (float)h) {
                        dst2[py * in2_w + px] = 0;
                    } else {
                        float pix[3];
                        sample_rgb_bilinear(rgb, w, h, stride, sx, sy, pix);
                        float gray = 0.299f * pix[0] + 0.587f * pix[1] + 0.114f * pix[2];
                        int q = (int)lrintf(((gray - 127.5f) / 127.5f) * qscale);
                        dst2[py * in2_w + px] = (int8_t)clamp_i(q, -128, 127);
                    }
                }
            }
        }

        double t0 = time_ms_now();
        int rc = hal_npu_forward(model2);
        infer_ms += time_ms_now() - t0;
        if (rc != 0) continue;

        float logits[7];
        float max_v = -1e9f;
        for (int c = 0; c < 7; c++) {
            logits[c] = read_tensor_val(out2, (size_t)c);
            if (logits[c] > max_v) max_v = logits[c];
        }
        float sum_e = 0.0f;
        int best_c = 0;
        for (int c = 0; c < 7; c++) {
            logits[c] = expf(logits[c] - max_v);
            sum_e += logits[c];
            if (logits[c] > logits[best_c]) best_c = c;
        }
        if (sum_e > 0.0f) {
            d.cls = best_c;
            d.label = kEmotionLabels[best_c];
            d.score = logits[best_c] / sum_e;
        }
    }
}

static inline float kp_dist(const std::vector<KeyPoint> &kps, int a, int b) {
    float dx = (float)(kps[a].x - kps[b].x);
    float dy = (float)(kps[a].y - kps[b].y);
    return sqrtf(dx * dx + dy * dy);
}

static const char *classify_hand_gesture(const std::vector<KeyPoint> &kps) {
    if (kps.size() < 21) return "HAND";
    float palm = std::max(1.0f, kp_dist(kps, 0, 9));

    auto finger_ext = [&](int mcp, int pip, int tip) -> bool {
        float d_tip_w = kp_dist(kps, 0, tip);
        float d_pip_w = kp_dist(kps, 0, pip);
        float d_tip_m = kp_dist(kps, mcp, tip);
        float d_pip_m = kp_dist(kps, mcp, pip);
        return (d_tip_w > d_pip_w * 1.08f) && (d_tip_m > d_pip_m * 1.15f);
    };

    bool thumb_ext = (kp_dist(kps, 4, 17) > kp_dist(kps, 2, 17) * 1.15f) &&
                     (kp_dist(kps, 4, 5) > palm * 0.45f) &&
                     (kp_dist(kps, 0, 4) > kp_dist(kps, 0, 3) * 1.05f);
    bool idx_ext = finger_ext(5, 6, 8);
    bool mid_ext = finger_ext(9, 10, 12);
    bool ring_ext = finger_ext(13, 14, 16);
    bool pinky_ext = finger_ext(17, 18, 20);

    float pinch = kp_dist(kps, 4, 8);
    if (pinch < palm * 0.40f && mid_ext && ring_ext) return "OK";
    if (thumb_ext && idx_ext && mid_ext && ring_ext && pinky_ext) return "PALM";
    if (!thumb_ext && idx_ext && mid_ext && ring_ext && pinky_ext) return "PALM";
    if (idx_ext && mid_ext && !ring_ext && !pinky_ext) return "PEACE";
    if (idx_ext && !mid_ext && !ring_ext && !pinky_ext) return "POINT";
    if (thumb_ext && !idx_ext && !mid_ext && !ring_ext && !pinky_ext) return "THUMB_UP";
    if (!thumb_ext && !idx_ext && !mid_ext && !ring_ext && !pinky_ext) return "FIST";
    return "HAND";
}

void decode_hand_pipeline(const HalTensor *outs, int out_num,
                                 HalNpuModel *model2,
                                 int in2_w, int in2_h, bool in2_nhwc,
                                 const std::vector<float> &anchors,
                                 const Letterbox &lb,
                                 const uint8_t *rgb, int w, int h, int stride,
                                 float conf_thresh, float nms_thresh,
                                 std::vector<DetBox> &dets, double &infer_ms) {
    if (out_num < 2 || anchors.empty() || !model2 || in2_w <= 0 || in2_h <= 0) return;
    const HalTensor *box_out = nullptr;
    const HalTensor *score_out = nullptr;
    for (int i = 0; i < out_num; i++) {
        if (outs[i].dim_size >= 3 && outs[i].dim[2] == 18) box_out = &outs[i];
        else score_out = &outs[i];
    }
    if (!box_out || !score_out) return;

    int n_anc = std::min((int)box_out->dim[1], (int)(anchors.size() / 4));
    // A palm proposal is provisional until the landmark model confirms hand presence.
    float conf_th1 = std::max(0.30f, conf_thresh);

    struct HandCand {
        float x, y, w, h, score, angle;
    };
    std::vector<HandCand> cands;

    for (int i = 0; i < n_anc; i++) {
        float sc = sigmoidf_fast(read_tensor_val(score_out, (size_t)i));
        if (sc < conf_th1) continue;

        const float *a = &anchors[(size_t)i * 4];
        size_t base = (size_t)i * 18;
        float bw_m = read_tensor_val(box_out, base + 2) * a[2];
        float bh_m = read_tensor_val(box_out, base + 3) * a[3];
        float bx_m = read_tensor_val(box_out, base + 0) + a[0] - bw_m * 0.5f;
        float by_m = read_tensor_val(box_out, base + 1) + a[1] - bh_m * 0.5f;
        float p0_x_m = a[0] + read_tensor_val(box_out, base + 4);
        float p0_y_m = a[1] + read_tensor_val(box_out, base + 5);
        float p2_x_m = a[0] + read_tensor_val(box_out, base + 8);
        float p2_y_m = a[1] + read_tensor_val(box_out, base + 9);
        float angle = atan2f(p2_y_m - p0_y_m, p2_x_m - p0_x_m) + (float)M_PI * 0.5f;

        HandCand hc;
        hc.x = lb_to_out_x(lb, bx_m);
        hc.y = lb_to_out_y(lb, by_m);
        hc.w = bw_m / lb.scale;
        hc.h = bh_m / lb.scale;
        hc.score = sc;
        hc.angle = angle;
        if (hc.w > 4.0f && hc.h > 4.0f) cands.push_back(hc);
    }

    std::sort(cands.begin(), cands.end(), [](const HandCand &a, const HandCand &b) {
        return a.score > b.score;
    });
    std::vector<HandCand> kept;
    std::vector<bool> supp(cands.size(), false);
    for (size_t i = 0; i < cands.size(); i++) {
        if (supp[i]) continue;
        kept.push_back(cands[i]);
        if (kept.size() >= 4) break;
        for (size_t j = i + 1; j < cands.size(); j++) {
            if (supp[j]) continue;
            if (iou_rect(cands[i].x, cands[i].y, cands[i].x + cands[i].w, cands[i].y + cands[i].h,
                         cands[j].x, cands[j].y, cands[j].x + cands[j].w, cands[j].y + cands[j].h) > nms_thresh) {
                supp[j] = true;
            }
        }
    }

    HalTensor *ins2 = model2->inputs;
    HalTensor *outs2 = model2->outputs;
    HalTensor *in2 = &ins2[0];

    const HalTensor *lr_out = nullptr;
    const HalTensor *sc2_out = nullptr;
    const HalTensor *pts_out = nullptr;
    for (int i = 0; i < model2->out_num; i++) {
        if (outs2[i].dim[1] == 63 || outs2[i].count == 63) {
            pts_out = &outs2[i];
        } else if (outs2[i].name && strstr(outs2[i].name, "score") != NULL) {
            sc2_out = &outs2[i];
        } else {
            lr_out = &outs2[i];
        }
    }
    if (!lr_out || !sc2_out || !pts_out) return;

    for (size_t i = 0; i < kept.size(); i++) {
        const HandCand &hc = kept[i];
        const float cos_t = cosf(hc.angle);
        const float sin_t = sinf(hc.angle);
        // Shift toward the fingers in the rotated palm's coordinate system.
        const float offset = 0.5f * hc.h;
        const float cx = hc.x + hc.w * 0.5f + offset * sin_t;
        const float cy = hc.y + hc.h * 0.5f - offset * cos_t;
        const float hand_size = 2.6f * std::max(hc.w, hc.h);
        if (hand_size < 8.0f) continue;

        if (in2->fmt == HAL_FMT_INT8) {
            int8_t *dst2 = (int8_t *)in2->data;
            float qscale = (in2->qscale > 0.0f) ? in2->qscale : 127.0f;
            float qf = qscale / 255.0f;
            int hw2 = in2_w * in2_h;
            for (int v = 0; v < in2_h; v++) {
                float nv = ((float)v + 0.5f) / (float)in2_h - 0.5f;
                for (int u = 0; u < in2_w; u++) {
                    float nu = ((float)u + 0.5f) / (float)in2_w - 0.5f;
                    float ox = cx + hand_size * (nu * cos_t - nv * sin_t);
                    float oy = cy + hand_size * (nu * sin_t + nv * cos_t);
                    float sx = ox * (float)w / (float)lb.out_w;
                    float sy = oy * (float)h / (float)lb.out_h;
                    int8_t qr = 0, qg = 0, qb = 0;
                    if (sx >= 0.0f && sx < (float)w && sy >= 0.0f && sy < (float)h) {
                        float pix[3];
                        sample_rgb_bilinear(rgb, w, h, stride, sx, sy, pix);
                        qr = (int8_t)clamp_i((int)lrintf(pix[0] * qf), -128, 127);
                        qg = (int8_t)clamp_i((int)lrintf(pix[1] * qf), -128, 127);
                        qb = (int8_t)clamp_i((int)lrintf(pix[2] * qf), -128, 127);
                    }
                    if (in2_nhwc) {
                        int off = (v * in2_w + u) * 3;
                        dst2[off + 0] = qr;
                        dst2[off + 1] = qg;
                        dst2[off + 2] = qb;
                    } else {
                        int idx = v * in2_w + u;
                        dst2[idx] = qr;
                        dst2[hw2 + idx] = qg;
                        dst2[2 * hw2 + idx] = qb;
                    }
                }
            }
        }

        double t0 = time_ms_now();
        int rc = hal_npu_forward(model2);
        infer_ms += time_ms_now() - t0;
        if (rc != 0) continue;

        float score2 = sigmoidf_fast(read_tensor_val(sc2_out, 0));
        if (score2 < 0.50f) continue;
        float lr_val = sigmoidf_fast(read_tensor_val(lr_out, 0));
        const char *lr = (lr_val > 0.5f) ? "R" : "L";

        DetBox box;
        box.cls = (lr_val > 0.5f) ? 1 : 0;
        box.score = score2;
        box.kps.reserve(21);

        int min_x = lb.out_w - 1, min_y = lb.out_h - 1, max_x = 0, max_y = 0;
        for (int k = 0; k < 21; k++) {
            float px_m = read_tensor_val(pts_out, (size_t)k * 3 + 0);
            float py_m = read_tensor_val(pts_out, (size_t)k * 3 + 1);
            float nu = px_m / (float)in2_w - 0.5f;
            float nv = py_m / (float)in2_h - 0.5f;
            float ox = cx + hand_size * (nu * cos_t - nv * sin_t);
            float oy = cy + hand_size * (nu * sin_t + nv * cos_t);
            KeyPoint kp;
            kp.x = (int)lrintf(ox);
            kp.y = (int)lrintf(oy);
            kp.score = score2;
            box.kps.push_back(kp);
            min_x = std::min(min_x, kp.x);
            min_y = std::min(min_y, kp.y);
            max_x = std::max(max_x, kp.x);
            max_y = std::max(max_y, kp.y);
        }

        int span = std::max(max_x - min_x, max_y - min_y);
        int pad = std::max(10, (int)lrintf((float)span * 0.08f));
        box.x1 = clamp_i(min_x - pad, 0, lb.out_w - 1);
        box.y1 = clamp_i(min_y - pad, 0, lb.out_h - 1);
        box.x2 = clamp_i(max_x + pad, 0, lb.out_w - 1);
        box.y2 = clamp_i(max_y + pad, 0, lb.out_h - 1);
        box.label = std::string(classify_hand_gesture(box.kps)) + "(" + lr + ")";
        if (box.x2 <= box.x1 || box.y2 <= box.y1) continue;
        // Anchors that survive palm NMS can still regress the same hand.
        const bool duplicate = std::any_of(dets.begin(), dets.end(), [&](const DetBox &previous) {
            const int previous_span = std::max(previous.x2 - previous.x1, previous.y2 - previous.y1);
            const float limit = 0.22f * std::min(span, previous_span);
            for (const int joint : {0, 9}) {
                const float dx = box.kps[joint].x - previous.kps[joint].x;
                const float dy = box.kps[joint].y - previous.kps[joint].y;
                if (dx * dx + dy * dy > limit * limit) return false;
            }
            return true;
        });
        if (!duplicate) dets.push_back(std::move(box));
    }
}

void decode_ocr_pipeline(const HalTensor *det_out,
                                HalNpuModel *model2,
                                int in2_w, int in2_h,
                                const std::vector<std::string> &keys,
                                const Letterbox &lb,
                                const uint8_t *rgb, int w, int h, int stride,
                                std::vector<DetBox> &dets, double &infer_ms) {
    if (!det_out || !model2 || in2_w <= 0 || in2_h <= 0 || det_out->dim_size != 4) return;
    int map_h = det_out->dim[2];
    int map_w = det_out->dim[3];
    if (map_h <= 0 || map_w <= 0) return;

    int x_lo = clamp_i(lb.pad_x, 0, map_w - 1);
    int x_hi = clamp_i(lb.pad_x + lb.new_w, 0, map_w);
    int y_lo = clamp_i(lb.pad_y, 0, map_h - 1);
    int y_hi = clamp_i(lb.pad_y + lb.new_h, 0, map_h);

    struct OcrCand {
        int x1, y1, x2, y2;
        float score;
    };
    std::vector<OcrCand> boxes;
    std::vector<uint8_t> visited((size_t)(map_w * map_h), 0);
    std::vector<int> queue;
    queue.reserve(4096);

    const bool map_f32 = (det_out->fmt == HAL_FMT_FP32);
    const float *map_ptr = map_f32 ? (const float *)det_out->data : nullptr;
    auto prob_at = [&](int px, int py) -> float {
        size_t idx = (size_t)py * (size_t)map_w + (size_t)px;
        return map_f32 ? map_ptr[idx] : read_tensor_val(det_out, idx);
    };

    static const int dx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const int dy8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

    for (int y = y_lo; y < y_hi; y++) {
        for (int x = x_lo; x < x_hi; x++) {
            int start_idx = y * map_w + x;
            if (visited[start_idx] || prob_at(x, y) <= 0.30f) continue;

            queue.clear();
            queue.push_back(start_idx);
            visited[start_idx] = 1;
            int min_x = x, max_x = x, min_y = y, max_y = y;
            float sum_p = 0.0f;
            size_t head = 0;

            while (head < queue.size()) {
                int cur = queue[head++];
                int cx = cur % map_w;
                int cy = cur / map_w;
                sum_p += prob_at(cx, cy);
                if (cx < min_x) min_x = cx;
                if (cx > max_x) max_x = cx;
                if (cy < min_y) min_y = cy;
                if (cy > max_y) max_y = cy;

                for (int d = 0; d < 8; d++) {
                    int nx = cx + dx8[d];
                    int ny = cy + dy8[d];
                    if (nx < x_lo || nx >= x_hi || ny < y_lo || ny >= y_hi) continue;
                    int nidx = ny * map_w + nx;
                    if (!visited[nidx] && prob_at(nx, ny) > 0.30f) {
                        visited[nidx] = 1;
                        queue.push_back(nidx);
                    }
                }
            }

            int bw = max_x - min_x + 1;
            int bh = max_y - min_y + 1;
            float mean_sc = sum_p / (float)queue.size();
            if ((int)queue.size() < 8 || std::max(bw, bh) < 8 || mean_sc <= 0.50f) continue;

            float pad_w = std::max(2.0f, (float)bw * 0.12f);
            float pad_h = std::max(2.0f, (float)bh * 0.12f);
            OcrCand c;
            c.x1 = clamp_i((int)floorf((float)min_x - pad_w), x_lo, x_hi - 1);
            c.y1 = clamp_i((int)floorf((float)min_y - pad_h), y_lo, y_hi - 1);
            c.x2 = clamp_i((int)ceilf((float)(max_x + 1) + pad_w), x_lo + 1, x_hi);
            c.y2 = clamp_i((int)ceilf((float)(max_y + 1) + pad_h), y_lo + 1, y_hi);
            c.score = mean_sc;
            boxes.push_back(c);
        }
    }

    if (boxes.empty()) return;
    std::sort(boxes.begin(), boxes.end(), [](const OcrCand &a, const OcrCand &b) {
        return a.score > b.score;
    });
    if (boxes.size() > 5) boxes.resize(5);

    HalTensor *ins2 = model2->inputs;
    HalTensor *outs2 = model2->outputs;
    HalTensor *in2 = &ins2[0];
    HalTensor *out2 = &outs2[0];
    if (out2->dim_size < 3) return;
    int t_steps = out2->dim[1];
    int vocab = out2->dim[2];
    if (t_steps <= 0 || vocab <= 2) return;

    int hw2 = in2_w * in2_h;
    for (size_t i = 0; i < boxes.size(); i++) {
        const OcrCand &bc = boxes[i];
        float ox1 = clamp_f(lb_to_out_x(lb, (float)bc.x1), 0.0f, (float)(lb.out_w - 1));
        float oy1 = clamp_f(lb_to_out_y(lb, (float)bc.y1), 0.0f, (float)(lb.out_h - 1));
        float ox2 = clamp_f(lb_to_out_x(lb, (float)bc.x2), 0.0f, (float)lb.out_w);
        float oy2 = clamp_f(lb_to_out_y(lb, (float)bc.y2), 0.0f, (float)lb.out_h);
        float crop_w = ox2 - ox1;
        float crop_h = oy2 - oy1;
        if (crop_w < 2.0f || crop_h < 2.0f) continue;

        int rw = clamp_i((int)lrintf((float)in2_h * crop_w / crop_h), 1, in2_w);
        float sx1 = ox1 * (float)w / (float)lb.out_w;
        float sy1 = oy1 * (float)h / (float)lb.out_h;
        float sx2 = ox2 * (float)w / (float)lb.out_w;
        float sy2 = oy2 * (float)h / (float)lb.out_h;

        if (in2->fmt == HAL_FMT_INT8) {
            int8_t *dst2 = (int8_t *)in2->data;
            memset(dst2, 0, (size_t)3 * (size_t)hw2);
            float qscale = (in2->qscale > 0.0f) ? in2->qscale : 127.0f;
            int8_t *db = dst2;
            int8_t *dg = dst2 + hw2;
            int8_t *dr = dst2 + 2 * hw2;
            for (int py = 0; py < in2_h; py++) {
                float sy = sy1 + ((float)py + 0.5f) * (sy2 - sy1) / (float)in2_h;
                for (int px = 0; px < rw; px++) {
                    float sx = sx1 + ((float)px + 0.5f) * (sx2 - sx1) / (float)rw;
                    float pix[3];
                    sample_rgb_bilinear(rgb, w, h, stride, sx, sy, pix);
                    int idx = py * in2_w + px;
                    db[idx] = (int8_t)clamp_i((int)lrintf(((pix[2] - 127.5f) / 127.5f) * qscale), -128, 127);
                    dg[idx] = (int8_t)clamp_i((int)lrintf(((pix[1] - 127.5f) / 127.5f) * qscale), -128, 127);
                    dr[idx] = (int8_t)clamp_i((int)lrintf(((pix[0] - 127.5f) / 127.5f) * qscale), -128, 127);
                }
            }
        }

        double t0 = time_ms_now();
        int rc = hal_npu_forward(model2);
        infer_ms += time_ms_now() - t0;
        if (rc != 0) continue;

        std::string text;
        int prev_idx = 0;
        float rec_sum = 0.0f;
        int rec_cnt = 0;
        for (int t = 0; t < t_steps; t++) {
            size_t row = (size_t)t * (size_t)vocab;
            int best_idx = 0;
            float best_p = read_tensor_val(out2, row);
            for (int v = 1; v < vocab; v++) {
                float p = read_tensor_val(out2, row + (size_t)v);
                if (p > best_p) {
                    best_p = p;
                    best_idx = v;
                }
            }
            if (best_idx != 0 && best_idx != prev_idx) {
                if (best_idx >= 1 && best_idx <= (int)keys.size()) {
                    text += keys[best_idx - 1];
                } else if (best_idx == (int)keys.size() + 1) {
                    text += " ";
                }
                rec_sum += best_p;
                rec_cnt++;
            }
            prev_idx = best_idx;
        }

        while (!text.empty() && text.front() == ' ') text.erase(text.begin());
        while (!text.empty() && text.back() == ' ') text.pop_back();
        if (text.empty()) continue;

        DetBox box;
        box.cls = 0;
        box.label = text;
        box.score = (rec_cnt > 0) ? (rec_sum / (float)rec_cnt) : bc.score;
        box.x1 = clamp_i((int)lrintf(ox1), 0, lb.out_w - 1);
        box.y1 = clamp_i((int)lrintf(oy1), 0, lb.out_h - 1);
        box.x2 = clamp_i((int)lrintf(ox2), 0, lb.out_w - 1);
        box.y2 = clamp_i((int)lrintf(oy2), 0, lb.out_h - 1);
        if (box.x2 > box.x1 && box.y2 > box.y1) dets.push_back(box);
    }
}
