/* YOLO family decoders: v5 anchors, YOLO26 end-to-end heads, OBB, segmentation masks, keypoints. */
#include "core/ai/ai_detector.hpp"
#include "core/ai/ai_internal.h"

static const char *kDotaLabels[15] = {
    "plane", "ship", "storage tank", "baseball diamond", "tennis court",
    "basketball court", "ground track field", "harbor", "bridge", "large vehicle",
    "small vehicle", "helicopter", "roundabout", "soccer ball field", "swimming pool"
};

static const float kYolov5Anchors[3][6] = {
    {10.0f, 13.0f, 16.0f, 30.0f, 33.0f, 23.0f},
    {30.0f, 61.0f, 62.0f, 45.0f, 59.0f, 119.0f},
    {116.0f, 90.0f, 156.0f, 198.0f, 373.0f, 326.0f}
};

void decode_yolov5(const HalTensor *outs, int out_num, const Letterbox &lb,
                          float conf_thresh, float nms_thresh,
                          const std::string &single_label, std::vector<DetBox> &dets) {
    struct HeadRef {
        const HalTensor *t;
        int gh;
        int gw;
    };
    std::vector<HeadRef> heads;
    for (int i = 0; i < out_num; i++) {
        if (outs[i].dim_size == 4 && outs[i].dim[2] > 1 && outs[i].dim[3] > 1) {
            heads.push_back({&outs[i], outs[i].dim[2], outs[i].dim[3]});
        }
    }
    if (heads.size() != 3) return;
    std::sort(heads.begin(), heads.end(), [](const HeadRef &a, const HeadRef &b) {
        return (a.gh * a.gw) > (b.gh * b.gw);
    });

    std::vector<DetBox> cands;
    for (int li = 0; li < 3; li++) {
        const HalTensor *t = heads[li].t;
        int gh = heads[li].gh;
        int gw = heads[li].gw;
        int ch = t->dim[1];
        if (ch < 18 || (ch % 3) != 0) continue;
        int box_len = ch / 3;
        int class_num = box_len - 5;
        if (class_num <= 0 || class_num > 100) continue;

        int s = gw * gh;
        int anchor_stride = box_len * s;
        float scale_x = (float)lb.tw / (float)gw;
        float scale_y = (float)lb.th / (float)gh;

        for (int a = 0; a < 3; a++) {
            int base = a * anchor_stride;
            float aw = kYolov5Anchors[li][a * 2];
            float ah = kYolov5Anchors[li][a * 2 + 1];
            for (int y = 0; y < gh; y++) {
                for (int x = 0; x < gw; x++) {
                    int loc = y * gw + x;
                    float obj_score = sigmoidf_fast(read_tensor_val(t, (size_t)(base + 4 * s + loc)));
                    if (obj_score <= conf_thresh) continue;

                    int best_c = 0;
                    float best_cls_raw = read_tensor_val(t, (size_t)(base + 5 * s + loc));
                    for (int c = 1; c < class_num; c++) {
                        float v = read_tensor_val(t, (size_t)(base + (5 + c) * s + loc));
                        if (v > best_cls_raw) {
                            best_cls_raw = v;
                            best_c = c;
                        }
                    }
                    float total_score = obj_score * sigmoidf_fast(best_cls_raw);
                    if (total_score <= conf_thresh) continue;

                    float tx = sigmoidf_fast(read_tensor_val(t, (size_t)(base + 0 * s + loc)));
                    float ty = sigmoidf_fast(read_tensor_val(t, (size_t)(base + 1 * s + loc)));
                    float tw_raw = sigmoidf_fast(read_tensor_val(t, (size_t)(base + 2 * s + loc)));
                    float th_raw = sigmoidf_fast(read_tensor_val(t, (size_t)(base + 3 * s + loc)));

                    float bx = (tx * 2.0f + (float)x - 0.5f) * scale_x;
                    float by = (ty * 2.0f + (float)y - 0.5f) * scale_y;
                    float bw = (tw_raw * 2.0f) * (tw_raw * 2.0f) * aw;
                    float bh = (th_raw * 2.0f) * (th_raw * 2.0f) * ah;

                    DetBox box;
                    box.cls = best_c;
                    box.label = (class_num == 1) ? single_label : AiDetector::coco_label(best_c);
                    box.score = total_score;
                    box.x1 = clamp_i((int)lrintf(lb_to_out_x(lb, bx - bw * 0.5f)), 0, lb.out_w - 1);
                    box.y1 = clamp_i((int)lrintf(lb_to_out_y(lb, by - bh * 0.5f)), 0, lb.out_h - 1);
                    box.x2 = clamp_i((int)lrintf(lb_to_out_x(lb, bx + bw * 0.5f)), 0, lb.out_w - 1);
                    box.y2 = clamp_i((int)lrintf(lb_to_out_y(lb, by + bh * 0.5f)), 0, lb.out_h - 1);
                    if (box.x2 > box.x1 && box.y2 > box.y1) cands.push_back(box);
                }
            }
        }
    }
    run_nms(cands, nms_thresh, dets);
}

void decode_yolo26(const HalTensor *outs, int out_num, const Letterbox &lb,
                          float conf_thresh, const std::string &single_label,
                          std::vector<DetBox> &dets) {
    struct HeadPair {
        const HalTensor *tb;
        const HalTensor *tc;
        int gh;
        int gw;
    };
    std::vector<HeadPair> pairs;
    for (int i = 0; i < out_num; i++) {
        const HalTensor *t = &outs[i];
        if (t->dim_size != 4) continue;
        bool is_box = (t->name && strstr(t->name, "cv2") != NULL) || t->dim[1] == 4;
        if (!is_box) continue;
        int gh = t->dim[2];
        int gw = t->dim[3];
        for (int j = 0; j < out_num; j++) {
            if (j == i || outs[j].dim_size != 4) continue;
            bool is_cls = (outs[j].name && strstr(outs[j].name, "cv3") != NULL) ||
                          (outs[j].dim[1] != 4);
            if (is_cls && outs[j].dim[2] == gh && outs[j].dim[3] == gw) {
                pairs.push_back({t, &outs[j], gh, gw});
                break;
            }
        }
    }
    if (pairs.empty()) return;
    std::sort(pairs.begin(), pairs.end(), [](const HeadPair &a, const HeadPair &b) {
        return (a.gh * a.gw) > (b.gh * b.gw);
    });

    float c_clamped = clamp_f(conf_thresh, 0.01f, 0.999f);
    float raw_conf = -logf((1.0f / c_clamped) - 1.0f);

    for (size_t pi = 0; pi < pairs.size(); pi++) {
        const HalTensor *tb = pairs[pi].tb;
        const HalTensor *tc = pairs[pi].tc;
        int gh = pairs[pi].gh;
        int gw = pairs[pi].gw;
        int n_cls = tc->dim[1];
        if (n_cls <= 0 || n_cls > 100) continue;
        int ghw = gh * gw;
        float stride_x = (float)lb.tw / (float)gw;
        float stride_y = (float)lb.th / (float)gh;

        for (int ay = 0; ay < gh; ay++) {
            for (int ax = 0; ax < gw; ax++) {
                int loc = ay * gw + ax;
                int best_c = -1;
                float best_logit = raw_conf;
                for (int c = 0; c < n_cls; c++) {
                    float v = read_tensor_val(tc, (size_t)c * ghw + loc);
                    if (v > best_logit) {
                        best_logit = v;
                        best_c = c;
                    }
                }
                if (best_c < 0) continue;
                float score = sigmoidf_fast(best_logit);
                if (score <= conf_thresh) continue;

                float b0 = read_tensor_val(tb, (size_t)0 * ghw + loc);
                float b1 = read_tensor_val(tb, (size_t)1 * ghw + loc);
                float b2 = read_tensor_val(tb, (size_t)2 * ghw + loc);
                float b3 = read_tensor_val(tb, (size_t)3 * ghw + loc);

                float cx = ((float)ax + 0.5f) * stride_x;
                float cy = ((float)ay + 0.5f) * stride_y;
                float ix1 = clamp_f(cx - b0 * stride_x, 0.0f, (float)lb.tw);
                float iy1 = clamp_f(cy - b1 * stride_y, 0.0f, (float)lb.th);
                float ix2 = clamp_f(cx + b2 * stride_x, 0.0f, (float)lb.tw);
                float iy2 = clamp_f(cy + b3 * stride_y, 0.0f, (float)lb.th);

                DetBox box;
                box.cls = best_c;
                box.label = (n_cls == 1) ? single_label : AiDetector::coco_label(best_c);
                box.score = score;
                box.x1 = clamp_i((int)lrintf(lb_to_out_x(lb, ix1)), 0, lb.out_w - 1);
                box.y1 = clamp_i((int)lrintf(lb_to_out_y(lb, iy1)), 0, lb.out_h - 1);
                box.x2 = clamp_i((int)lrintf(lb_to_out_x(lb, ix2)), 0, lb.out_w - 1);
                box.y2 = clamp_i((int)lrintf(lb_to_out_y(lb, iy2)), 0, lb.out_h - 1);
                if (box.x2 > box.x1 && box.y2 > box.y1) dets.push_back(box);
            }
        }
    }
    std::sort(dets.begin(), dets.end(), [](const DetBox &a, const DetBox &b) {
        return a.score > b.score;
    });
    if (dets.size() > 30) dets.resize(30);
}

void decode_yolo_obb(const HalTensor *outs, int out_num, const Letterbox &lb,
                            float conf_thresh, float nms_thresh,
                            std::vector<DetBox> &dets) {
    int tb_idx = -1, tc_idx = -1, ta_idx = -1;
    for (int i = 0; i < out_num; i++) {
        if ((outs[i].name && strstr(outs[i].name, "dfl") != NULL) ||
            (outs[i].dim[1] == 1 && outs[i].dim[2] == 4)) {
            tb_idx = i;
        }
    }
    if (tb_idx < 0) return;
    int n_anc = (int)(outs[tb_idx].count / 4);
    for (int i = 0; i < out_num; i++) {
        if (i == tb_idx) continue;
        if (outs[i].dim[1] == 1 && (int)outs[i].count == n_anc) {
            ta_idx = i;
        } else if (outs[i].dim[1] > 1) {
            tc_idx = i;
        }
    }
    if (tc_idx < 0 || ta_idx < 0 || n_anc <= 0) return;

    const HalTensor *tb = &outs[tb_idx];
    const HalTensor *tc = &outs[tc_idx];
    const HalTensor *ta = &outs[ta_idx];
    int n_cls = (int)(tc->count / (size_t)n_anc);
    bool angle_need_sig = !(ta->name && strstr(ta->name, "Sigmoid") != NULL);

    std::vector<DetBox> cands;
    const int strides[3] = {8, 16, 32};
    int a_base = 0;
    for (int lv = 0; lv < 3; lv++) {
        int s = strides[lv];
        int gw = lb.tw / s;
        int gh = lb.th / s;
        int level_anc = gw * gh;
        if (a_base + level_anc > n_anc) break;
        for (int gy = 0; gy < gh; gy++) {
            for (int gx = 0; gx < gw; gx++) {
                int a = a_base + gy * gw + gx;
                int best_c = -1;
                float best_s = conf_thresh;
                for (int c = 0; c < n_cls; c++) {
                    float sc = read_tensor_val(tc, (size_t)c * n_anc + a);
                    if (sc > best_s) {
                        best_s = sc;
                        best_c = c;
                    }
                }
                if (best_c < 0) continue;

                float lt_x = read_tensor_val(tb, (size_t)0 * n_anc + a);
                float lt_y = read_tensor_val(tb, (size_t)1 * n_anc + a);
                float rb_x = read_tensor_val(tb, (size_t)2 * n_anc + a);
                float rb_y = read_tensor_val(tb, (size_t)3 * n_anc + a);
                float ang_val = read_tensor_val(ta, (size_t)a);
                float angle = (angle_need_sig ? sigmoidf_fast(ang_val) : ang_val) - 0.25f;
                float angle_rad = angle * (float)M_PI;
                float cos_a = cosf(angle_rad);
                float sin_a = sinf(angle_rad);

                float xf = (rb_x - lt_x) * 0.5f;
                float yf = (rb_y - lt_y) * 0.5f;
                float bw_m = (lt_x + rb_x) * (float)s;
                float bh_m = (lt_y + rb_y) * (float)s;
                float cx_m = ((xf * cos_a - yf * sin_a) + (float)gx + 0.5f) * (float)s;
                float cy_m = ((xf * sin_a + yf * cos_a) + (float)gy + 0.5f) * (float)s;

                float hw = bw_m * 0.5f;
                float hh = bh_m * 0.5f;
                const float lx[4] = {-hw, +hw, +hw, -hw};
                const float ly[4] = {-hh, -hh, +hh, +hh};

                DetBox box;
                box.cls = best_c;
                box.label = (best_c >= 0 && best_c < 15) ? kDotaLabels[best_c] : "obb";
                box.score = best_s;
                box.anchor_idx = a;
                box.gx = gx;
                box.gy = gy;
                box.stride = s;

                int min_x = lb.out_w - 1, min_y = lb.out_h - 1, max_x = 0, max_y = 0;
                box.kps.reserve(4);
                for (int k = 0; k < 4; k++) {
                    float ix = cx_m + lx[k] * cos_a - ly[k] * sin_a;
                    float iy = cy_m + lx[k] * sin_a + ly[k] * cos_a;
                    int ox = (int)lrintf(lb_to_out_x(lb, ix));
                    int oy = (int)lrintf(lb_to_out_y(lb, iy));
                    KeyPoint kp;
                    kp.x = ox;
                    kp.y = oy;
                    kp.score = best_s;
                    box.kps.push_back(kp);
                    min_x = std::min(min_x, ox);
                    min_y = std::min(min_y, oy);
                    max_x = std::max(max_x, ox);
                    max_y = std::max(max_y, oy);
                }
                box.x1 = clamp_i(min_x, 0, lb.out_w - 1);
                box.y1 = clamp_i(min_y, 0, lb.out_h - 1);
                box.x2 = clamp_i(max_x, 0, lb.out_w - 1);
                box.y2 = clamp_i(max_y, 0, lb.out_h - 1);
                if (box.x2 > box.x1 && box.y2 > box.y1) cands.push_back(box);
            }
        }
        a_base += level_anc;
    }
    run_nms(cands, nms_thresh, dets);
}

void build_seg_mask(const HalTensor *tmc, const HalTensor *tproto,
                           int n_anc, const Letterbox &lb,
                           const std::vector<DetBox> &dets, SegMask *seg_out) {
    seg_out->w = 80;
    seg_out->h = 45;
    seg_out->grid.assign(80 * 45, 0);
    if (!tmc || !tproto || dets.empty()) return;

    std::vector<DetBox> insts = dets;
    if (insts.size() > 16) insts.resize(16);
    std::stable_sort(insts.begin(), insts.end(), [](const DetBox &a, const DetBox &b) {
        long long area_a = (long long)(a.x2 - a.x1) * (long long)(a.y2 - a.y1);
        long long area_b = (long long)(b.x2 - b.x1) * (long long)(b.y2 - b.y1);
        return area_a > area_b;
    });

    const size_t plane = 56u * 80u;
    const bool proto_f32 = (tproto->fmt == HAL_FMT_FP32);
    const float *proto_ptr = proto_f32 ? (const float *)tproto->data : nullptr;

    for (size_t i = 0; i < insts.size(); i++) {
        const DetBox &d = insts[i];
        if (d.anchor_idx < 0 || d.anchor_idx >= n_anc) continue;

        float w[32];
        for (int k = 0; k < 32; k++) {
            w[k] = read_tensor_val(tmc, (size_t)k * n_anc + d.anchor_idx);
        }

        int gx0 = clamp_i((d.x1 * 80) / lb.out_w, 0, 79);
        int gx1 = clamp_i((d.x2 * 80) / lb.out_w, 0, 79);
        int gy0 = clamp_i((d.y1 * 45) / lb.out_h, 0, 44);
        int gy1 = clamp_i((d.y2 * 45) / lb.out_h, 0, 44);
        uint8_t cls_val = (uint8_t)((d.cls % 250) + 1);

        for (int gy = gy0; gy <= gy1; gy++) {
            int my = clamp_i((int)(((float)lb.pad_y + ((float)gy + 0.5f) * (float)lb.new_h / 45.0f) *
                                   56.0f / (float)lb.th), 0, 55);
            size_t row_off = (size_t)my * 80u;
            for (int gx = gx0; gx <= gx1; gx++) {
                int mx = clamp_i((int)(((float)lb.pad_x + ((float)gx + 0.5f) * (float)lb.new_w / 80.0f) *
                                       80.0f / (float)lb.tw), 0, 79);
                size_t off = row_off + (size_t)mx;
                float dot = 0.0f;
                if (proto_f32) {
                    for (int k = 0; k < 32; k++) {
                        dot += w[k] * proto_ptr[(size_t)k * plane + off];
                    }
                } else {
                    for (int k = 0; k < 32; k++) {
                        dot += w[k] * read_tensor_val(tproto, (size_t)k * plane + off);
                    }
                }
                if (dot > 0.0f) {
                    seg_out->grid[gy * 80 + gx] = cls_val;
                }
            }
        }
    }
}

void decode_keypoints_post_nms(const HalTensor *tkp, int n_anc, int n_kp,
                                      const Letterbox &lb, std::vector<DetBox> &dets) {
    float kp_thresh = (n_kp == 17) ? 0.50f : 0.30f;
    for (size_t i = 0; i < dets.size(); i++) {
        DetBox &d = dets[i];
        if (d.anchor_idx < 0 || d.anchor_idx >= n_anc || d.stride <= 0) continue;
        float bw = (float)std::max(1, d.x2 - d.x1);
        float bh = (float)std::max(1, d.y2 - d.y1);
        float margin_x = std::max(32.0f, bw * 0.25f);
        float margin_y = std::max(32.0f, bh * 0.25f);

        d.kps.reserve((size_t)n_kp);
        for (int k = 0; k < n_kp; k++) {
            float kx_raw = read_tensor_val(tkp, (size_t)(k * 3 + 0) * n_anc + d.anchor_idx);
            float ky_raw = read_tensor_val(tkp, (size_t)(k * 3 + 1) * n_anc + d.anchor_idx);
            float ks_raw = read_tensor_val(tkp, (size_t)(k * 3 + 2) * n_anc + d.anchor_idx);
            float ks = sigmoidf_fast(ks_raw);
            float ix = (kx_raw * 2.0f + (float)d.gx) * (float)d.stride;
            float iy = (ky_raw * 2.0f + (float)d.gy) * (float)d.stride;
            float ox = lb_to_out_x(lb, ix);
            float oy = lb_to_out_y(lb, iy);

            KeyPoint kp;
            bool valid = (ks >= kp_thresh) &&
                         (ox >= -16.0f && ox <= (float)lb.out_w + 16.0f) &&
                         (oy >= -16.0f && oy <= (float)lb.out_h + 16.0f) &&
                         (ox >= (float)d.x1 - margin_x && ox <= (float)d.x2 + margin_x) &&
                         (oy >= (float)d.y1 - margin_y && oy <= (float)d.y2 + margin_y);
            if (!valid) {
                kp.x = -1;
                kp.y = -1;
                kp.score = 0.0f;
            } else {
                kp.x = (int)lrintf(ox);
                kp.y = (int)lrintf(oy);
                kp.score = ks;
            }
            d.kps.push_back(kp);
        }
    }
}
