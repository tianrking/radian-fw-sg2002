/* AiDetector: model loading and the per-model decode dispatch. Chip-independent; the NPU is
 * reached only through hal/npu.h. */
#include "core/ai/ai_detector.hpp"
#include "core/ai/ai_internal.h"

#include "common/paths.h"

static const char *kCocoLabels[80] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
};

const char *AiDetector::coco_label(int cls_id) {
    if (cls_id >= 0 && cls_id < 80) return kCocoLabels[cls_id];
    return "obj";
}

AiDetector::AiDetector() {}

AiDetector::~AiDetector() {
    unload();
}

void AiDetector::unload() {
    if (model2_) {
        hal_npu_unload(model2_);
        model2_ = nullptr;
    }
    in2_w_ = 0;
    in2_h_ = 0;
    in2_nhwc_ = false;

    if (model_) {
        hal_npu_unload(model_);
        model_ = nullptr;
    }
    inputs_ = nullptr;
    outputs_ = nullptr;
    in_num_ = 0;
    out_num_ = 0;
    loaded_ = false;
    custom_labels_.clear();
    hand_anchors_.clear();
}

bool AiDetector::load_labels(const char *txt_path, bool preserve_whitespace) {
    custom_labels_.clear();
    FILE *fp = fopen(txt_path, "r");
    if (!fp) return false;
    char line[512];
    while (fgets(line, sizeof(line), fp)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r' ||
                           (!preserve_whitespace && line[len - 1] == ' '))) {
            line[--len] = '\0';
        }
        char *p = line;
        if (!preserve_whitespace) {
            while (*p == ' ' || *p == '\t') p++;
        }
        if (*p) custom_labels_.push_back(std::string(p));
    }
    fclose(fp);
    printf("[AI] Loaded %zu labels from %s\n", custom_labels_.size(), txt_path);
    return !custom_labels_.empty();
}

bool AiDetector::load_hand_anchors(const char *csv_path) {
    hand_anchors_.clear();
    FILE *fp = fopen(csv_path, "r");
    if (!fp) {
        fprintf(stderr, "[AI] Failed to open hand anchors: %s\n", csv_path);
        return false;
    }
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        float ax = 0.0f, ay = 0.0f, aw = 1.0f, ah = 1.0f;
        if (sscanf(line, "%f,%f,%f,%f", &ax, &ay, &aw, &ah) == 4) {
            hand_anchors_.push_back(ax * (float)in_w_);
            hand_anchors_.push_back(ay * (float)in_h_);
            hand_anchors_.push_back(aw);
            hand_anchors_.push_back(ah);
        }
    }
    fclose(fp);
    printf("[AI] Loaded %zu hand anchors from %s\n", hand_anchors_.size() / 4, csv_path);
    return !hand_anchors_.empty();
}

bool AiDetector::load_secondary_model(const char *path) {
    if (!path) {
        fprintf(stderr, "[AI] Stage-2 model is not available on this platform\n");
        return false;
    }
    HalNpuModel *m2 = hal_npu_load(path, HAL_NPU_SECONDARY);
    if (!m2) return false;
    HalTensor *ins2 = m2->inputs, *outs2 = m2->outputs;
    int32_t out_n2 = m2->out_num;
    model2_ = m2;

    HalTensor *in2 = &ins2[0];
    if (in2->dim_size == 4) {
        if (in2->dim[1] == 3) {
            in2_nhwc_ = false;
            in2_h_ = in2->dim[2];
            in2_w_ = in2->dim[3];
        } else {
            in2_nhwc_ = true;
            in2_h_ = in2->dim[1];
            in2_w_ = in2->dim[2];
        }
    }
    printf("[AI] Loaded stage-2 (%s): in=[%d,%d,%d,%d] fmt=%d qscale=%.6f, out_num=%d\n",
           path, in2->dim[0], in2->dim[1], in2->dim[2], in2->dim[3],
           in2->raw_fmt, in2->qscale, out_n2);
    for (int i = 0; i < out_n2; i++) {
        printf("[AI]   s2 out[%d] '%s': dim=(%d,%d,%d,%d) fmt=%d\n",
               i, outs2[i].name ? outs2[i].name : "?",
               outs2[i].dim[0], outs2[i].dim[1],
               outs2[i].dim[2], outs2[i].dim[3],
               outs2[i].raw_fmt);
    }
    fflush(stdout);
    return true;
}

bool AiDetector::load_model(const char *name, const char *path) {
    unload();
    HalNpuModel *m = hal_npu_load(path, HAL_NPU_PRIMARY);
    if (!m) return false;

    HalTensor *ins = m->inputs;
    HalTensor *outs = m->outputs;
    int32_t in_n = m->in_num, out_n = m->out_num;

    model_ = m;
    inputs_ = ins;
    outputs_ = outs;
    in_num_ = in_n;
    out_num_ = out_n;
    model_name_ = name ? name : "yolo11n";

    in_bgr_ = false;
    for (int c = 0; c < 3; c++) {
        mean_[c] = 0.0f;
        scale_[c] = 1.0f / 255.0f;
    }

    if (model_name_ == "hand") single_label_ = "hand";
    else if (model_name_ == "qrcode") single_label_ = "qrcode";
    else if (model_name_ == "face" || model_name_ == "emotion") single_label_ = "face";
    else if (model_name_ == "pose") single_label_ = "person";
    else if (model_name_ == "ocr") single_label_ = "text";
    else single_label_ = "obj";

    HalTensor *in0 = &ins[0];
    if (in0->dim_size == 4) {
        if (in0->dim[1] == 3) {
            in_nhwc_ = false;
            in_h_ = in0->dim[2];
            in_w_ = in0->dim[3];
        } else {
            in_nhwc_ = true;
            in_h_ = in0->dim[1];
            in_w_ = in0->dim[2];
        }
    }

    if (model_name_ == "marine" || outs[0].count == 1000) {
        in_bgr_ = false;
        mean_[0] = 123.675f; mean_[1] = 116.28f; mean_[2] = 103.53f;
        scale_[0] = 0.01712475f; scale_[1] = 0.01750700f; scale_[2] = 0.01742919f;
        load_labels(OD_MODEL_DIR "/imagenet_classes.txt", false);
    } else if (model_name_ == "clip") {
        /* MobileCLIP image tower: RGB, mean 0, scale 1/255 (tensor shape/layout read above). */
        in_bgr_ = false;
        for (int c = 0; c < 3; c++) {
            mean_[c] = 0.0f;
            scale_[c] = 1.0f / 255.0f;
        }
        /* Output is either one pooled embedding (dim values) or one embedding per grid cell
         * (1 x dim x rows x cols). */
        clip_grid_w_ = 0;
        clip_grid_h_ = 0;
        if (out_n < 1 || clip_dim_ <= 0 || (outs[0].count % (size_t)clip_dim_) != 0) {
            fprintf(stderr, "[CLIP] Output count %d is not a multiple of prompt dim %d (model/prompts mismatch)\n",
                    out_n > 0 ? (int)outs[0].count : -1, clip_dim_);
        } else if ((int)outs[0].count == clip_dim_) {
            clip_grid_w_ = 1;
            clip_grid_h_ = 1;
        } else if (outs[0].dim_size == 4 && outs[0].dim[1] == clip_dim_) {
            clip_grid_h_ = outs[0].dim[2];
            clip_grid_w_ = outs[0].dim[3];
        }
        printf("[CLIP] Model grid %dx%d (%s)\n", clip_grid_w_, clip_grid_h_,
               (clip_grid_w_ * clip_grid_h_ > 1) ? "per-cell embeddings, regions available" : "pooled embedding only");
    } else if (model_name_ == "ocr") {
        in_bgr_ = true;
        mean_[0] = 123.675f; mean_[1] = 116.28f; mean_[2] = 103.53f;
        scale_[0] = 0.01712475f; scale_[1] = 0.01750700f; scale_[2] = 0.01742919f;
        if (!load_labels(OD_MODEL_DIR "/ppocr_keys_v1.txt", true) ||
            !load_secondary_model(hal_npu_aux_model_path("ocr_rec"))) {
            unload();
            return false;
        }
    } else if (model_name_ == "hand") {
        if (!load_hand_anchors(OD_MODEL_DIR "/anchors.csv") ||
            !load_secondary_model(hal_npu_aux_model_path("hand_landmarks"))) {
            unload();
            return false;
        }
    } else if (model_name_ == "emotion") {
        if (!load_secondary_model(hal_npu_aux_model_path("emotion_cls"))) {
            unload();
            return false;
        }
    }

    printf("[AI] Loaded '%s' (%s): in=[%d,%d,%d,%d] fmt=%d qscale=%.6f pix=%d, out_num=%d\n",
           model_name_.c_str(), path,
           in0->dim[0], in0->dim[1], in0->dim[2], in0->dim[3],
           in0->raw_fmt, in0->qscale, in0->raw_pixel_format, out_n);
    for (int i = 0; i < out_n; i++) {
        printf("[AI]   out[%d] '%s': dim=(%d,%d,%d,%d) fmt=%d qscale=%.6f\n",
               i, outs[i].name ? outs[i].name : "?",
               outs[i].dim[0], outs[i].dim[1],
               outs[i].dim[2], outs[i].dim[3],
               outs[i].raw_fmt, outs[i].qscale);
    }
    fflush(stdout);
    loaded_ = true;
    return true;
}

bool AiDetector::detect_rgb_packed(const uint8_t *rgb, int w, int h, int stride,
                                   int out_w, int out_h,
                                   float conf_thresh, float nms_thresh,
                                   std::vector<DetBox> &dets, double &infer_ms,
                                   SegMask *seg_out) {
    dets.clear();
    if (seg_out) {
        seg_out->w = 0;
        seg_out->h = 0;
        seg_out->grid.clear();
    }
    if (!loaded_ || !rgb) return false;

    HalTensor *ins = inputs_;
    HalTensor *outs = outputs_;
    HalTensor *in0 = &ins[0];

    Letterbox lb = make_letterbox(in_w_, in_h_, out_w, out_h);
    if (model_name_ == "clip") {
        /* Open-vocabulary matching sees the whole frame stretched over the input (no bars), so
         * the model's cell grid maps one-to-one onto the picture. */
        lb.new_w = in_w_;
        lb.new_h = in_h_;
        lb.pad_x = 0;
        lb.pad_y = 0;
    }
    fill_tensor_letterbox(in0, rgb, w, h, stride, lb, in_nhwc_, in_bgr_, mean_, scale_, model_name_ == "hand");

    double t0 = time_ms_now();
    int rc = hal_npu_forward(model_);
    infer_ms = time_ms_now() - t0;
    if (rc != 0) {
        return false; /* the platform has already logged the failure */
    }

    if (model_name_ == "clip") {
        decode_clip(&outs[0], out_w, out_h, dets);
        return true;
    }

    if (model_name_ == "hand") {
        decode_hand_pipeline(outs, out_num_, model2_,
                             in2_w_, in2_h_, in2_nhwc_, hand_anchors_, lb,
                             rgb, w, h, stride, conf_thresh, nms_thresh, dets, infer_ms);
        return true;
    }

    if (model_name_ == "ocr") {
        decode_ocr_pipeline(&outs[0], model2_,
                            in2_w_, in2_h_, custom_labels_, lb,
                            rgb, w, h, stride, dets, infer_ms);
        return true;
    }

    if (out_num_ == 1 && outs[0].count == 1000) {
        decode_classifier_top3(&outs[0], out_w, out_h, custom_labels_, dets);
        return true;
    }

    if (model_name_ == "yolo26n") {
        decode_yolo26(outs, out_num_, lb, conf_thresh, single_label_, dets);
        return true;
    }

    if (model_name_ == "obb") {
        decode_yolo_obb(outs, out_num_, lb, conf_thresh, nms_thresh, dets);
        return true;
    }

    if (out_num_ == 3 && outs[0].dim_size == 4 &&
        outs[0].dim[1] >= 18 && (outs[0].dim[1] % 3) == 0 &&
        outs[0].dim[2] > 1 && outs[0].dim[3] > 1 &&
        (!outs[0].name || strstr(outs[0].name, "dfl") == NULL)) {
        decode_yolov5(outs, out_num_, lb, conf_thresh, nms_thresh, single_label_, dets);
        return true;
    }

    std::vector<DetBox> cands;

    if (out_num_ == 1) {
        const HalTensor *o = &outs[0];
        int d1 = o->dim[1];
        int d2 = o->dim[2];
        bool ch_first = (d1 < d2);
        int ch = ch_first ? d1 : d2;
        int n_anc = ch_first ? d2 : d1;
        int n_cls = ch - 4;
        if (n_cls > 0 && n_cls <= 100) {
            for (int a = 0; a < n_anc; a++) {
                int best_c = -1;
                float best_s = conf_thresh;
                for (int c = 0; c < n_cls; c++) {
                    size_t idx = ch_first ? (size_t)(4 + c) * n_anc + a : (size_t)a * ch + (4 + c);
                    float s = read_tensor_val(o, idx);
                    if (s > best_s) {
                        best_s = s;
                        best_c = c;
                    }
                }
                if (best_c >= 0) {
                    float cx = read_tensor_val(o, ch_first ? 0 * n_anc + a : a * ch + 0);
                    float cy = read_tensor_val(o, ch_first ? 1 * n_anc + a : a * ch + 1);
                    float bw = read_tensor_val(o, ch_first ? 2 * n_anc + a : a * ch + 2);
                    float bh = read_tensor_val(o, ch_first ? 3 * n_anc + a : a * ch + 3);
                    DetBox box;
                    box.cls = best_c;
                    box.label = (n_cls == 1) ? single_label_ : coco_label(best_c);
                    box.score = best_s;
                    box.x1 = clamp_i((int)lrintf(lb_to_out_x(lb, cx - bw * 0.5f)), 0, out_w - 1);
                    box.y1 = clamp_i((int)lrintf(lb_to_out_y(lb, cy - bh * 0.5f)), 0, out_h - 1);
                    box.x2 = clamp_i((int)lrintf(lb_to_out_x(lb, cx + bw * 0.5f)), 0, out_w - 1);
                    box.y2 = clamp_i((int)lrintf(lb_to_out_y(lb, cy + bh * 0.5f)), 0, out_h - 1);
                    if (box.x2 > box.x1 && box.y2 > box.y1) cands.push_back(box);
                }
            }
        }
        run_nms(cands, nms_thresh, dets);
        return true;
    }

    if (out_num_ >= 2 && out_num_ < 6) {
        int tb_idx = -1, tc_idx = -1, tkp_idx = -1, tmc_idx = -1, tproto_idx = -1;
        for (int i = 0; i < out_num_; i++) {
            if (outs[i].name && strstr(outs[i].name, "dfl") != NULL) {
                tb_idx = i;
                break;
            }
        }
        if (tb_idx < 0) {
            for (int i = 0; i < out_num_; i++) {
                if (outs[i].dim[1] == 4 || (outs[i].dim[1] == 1 && outs[i].dim[2] == 4)) {
                    tb_idx = i;
                    break;
                }
            }
        }
        int n_anc = (tb_idx >= 0) ? (int)(outs[tb_idx].count / 4) : 0;

        for (int i = 0; i < out_num_; i++) {
            if (i == tb_idx) continue;
            if (outs[i].dim[1] == 32 && outs[i].dim[2] == 56 && outs[i].dim[3] == 80) {
                tproto_idx = i;
            } else if (n_anc > 0 && outs[i].dim[1] == 32 && (int)outs[i].count == 32 * n_anc) {
                tmc_idx = i;
            } else if (outs[i].dim[1] == 15 || outs[i].dim[1] == 51) {
                tkp_idx = i;
            } else if (outs[i].name && strstr(outs[i].name, "Sigmoid") != NULL) {
                tc_idx = i;
            }
        }
        if (tc_idx < 0) {
            for (int i = 0; i < out_num_; i++) {
                if (i == tb_idx || i == tkp_idx || i == tmc_idx || i == tproto_idx) continue;
                tc_idx = i;
                break;
            }
        }

        if (tb_idx >= 0 && tc_idx >= 0 && n_anc > 0) {
            const HalTensor *tb = &outs[tb_idx];
            const HalTensor *tc = &outs[tc_idx];
            const HalTensor *tkp = (tkp_idx >= 0) ? &outs[tkp_idx] : nullptr;
            const HalTensor *tmc = (tmc_idx >= 0) ? &outs[tmc_idx] : nullptr;
            const HalTensor *tproto = (tproto_idx >= 0) ? &outs[tproto_idx] : nullptr;
            int n_cls = (int)(tc->count / (size_t)n_anc);
            int n_kp = tkp ? (int)(tkp->count / (size_t)(n_anc * 3)) : 0;

            if (n_cls > 0 && n_cls <= 100) {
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
                            if (best_c >= 0) {
                                float dl = read_tensor_val(tb, (size_t)0 * n_anc + a);
                                float dt = read_tensor_val(tb, (size_t)1 * n_anc + a);
                                float dr = read_tensor_val(tb, (size_t)2 * n_anc + a);
                                float db = read_tensor_val(tb, (size_t)3 * n_anc + a);
                                float cx = (float)gx + 0.5f;
                                float cy = (float)gy + 0.5f;
                                float ix1 = (cx - dl) * (float)s;
                                float iy1 = (cy - dt) * (float)s;
                                float ix2 = (cx + dr) * (float)s;
                                float iy2 = (cy + db) * (float)s;

                                DetBox box;
                                box.cls = best_c;
                                box.label = (n_cls == 1) ? single_label_ : coco_label(best_c);
                                box.score = best_s;
                                box.anchor_idx = a;
                                box.gx = gx;
                                box.gy = gy;
                                box.stride = s;
                                box.x1 = clamp_i((int)lrintf(lb_to_out_x(lb, ix1)), 0, out_w - 1);
                                box.y1 = clamp_i((int)lrintf(lb_to_out_y(lb, iy1)), 0, out_h - 1);
                                box.x2 = clamp_i((int)lrintf(lb_to_out_x(lb, ix2)), 0, out_w - 1);
                                box.y2 = clamp_i((int)lrintf(lb_to_out_y(lb, iy2)), 0, out_h - 1);
                                if (box.x2 > box.x1 && box.y2 > box.y1) cands.push_back(box);
                            }
                        }
                    }
                    a_base += level_anc;
                }
            }

            run_nms(cands, nms_thresh, dets);

            if (tkp && n_kp > 0) {
                decode_keypoints_post_nms(tkp, n_anc, n_kp, lb, dets);
            }
            if (model_name_ == "emotion" && model2_) {
                run_emotion_stage2(model2_,
                                   in2_w_, in2_h_, rgb, w, h, stride, out_w, out_h, dets, infer_ms);
            }
            if (seg_out && tmc && tproto) {
                build_seg_mask(tmc, tproto, n_anc, lb, dets, seg_out);
            }
            return true;
        }
    }

    if (out_num_ >= 6) {
        /* Fallback multi-head YOLOv8/YOLO11 [1, 64, H, W] & [1, C, H, W] */
        for (int b_idx = 0; b_idx < out_num_; b_idx++) {
            if (outs[b_idx].dim[1] != 64) continue;
            int gh = outs[b_idx].dim[2];
            int gw = outs[b_idx].dim[3];
            int c_idx = -1;
            for (int j = 0; j < out_num_; j++) {
                if (j != b_idx && outs[j].dim[2] == gh && outs[j].dim[3] == gw &&
                    outs[j].dim[1] != 64) {
                    c_idx = j;
                    break;
                }
            }
            if (c_idx < 0) continue;
            const HalTensor *tb = &outs[b_idx];
            const HalTensor *tc = &outs[c_idx];
            int n_cls = tc->dim[1];
            int ghw = gh * gw;
            float stride_x = (float)lb.tw / (float)gw;
            float stride_y = (float)lb.th / (float)gh;
            float raw_conf = -logf((1.0f / clamp_f(conf_thresh, 0.01f, 0.999f)) - 1.0f);

            for (int y = 0; y < gh; y++) {
                for (int x = 0; x < gw; x++) {
                    int loc = y * gw + x;
                    int best_c = -1;
                    float best_raw = raw_conf;
                    for (int c = 0; c < n_cls; c++) {
                        float v = read_tensor_val(tc, (size_t)c * ghw + loc);
                        if (v > best_raw) {
                            best_raw = v;
                            best_c = c;
                        }
                    }
                    if (best_c < 0) continue;
                    float score = sigmoidf_fast(best_raw);
                    float ltrb[4] = {0};
                    for (int side = 0; side < 4; side++) {
                        float exp_sum = 0.0f;
                        float weighted = 0.0f;
                        float max_v = -1e9f;
                        float vals[16];
                        for (int k = 0; k < 16; k++) {
                            vals[k] = read_tensor_val(tb, (size_t)(side * 16 + k) * ghw + loc);
                            if (vals[k] > max_v) max_v = vals[k];
                        }
                        for (int k = 0; k < 16; k++) {
                            float e = expf(vals[k] - max_v);
                            exp_sum += e;
                            weighted += e * (float)k;
                        }
                        ltrb[side] = weighted / exp_sum;
                    }
                    float cx = (float)x + 0.5f;
                    float cy = (float)y + 0.5f;
                    DetBox box;
                    box.cls = best_c;
                    box.label = (n_cls == 1) ? single_label_ : coco_label(best_c);
                    box.score = score;
                    box.x1 = clamp_i((int)lrintf(lb_to_out_x(lb, (cx - ltrb[0]) * stride_x)), 0, out_w - 1);
                    box.y1 = clamp_i((int)lrintf(lb_to_out_y(lb, (cy - ltrb[1]) * stride_y)), 0, out_h - 1);
                    box.x2 = clamp_i((int)lrintf(lb_to_out_x(lb, (cx + ltrb[2]) * stride_x)), 0, out_w - 1);
                    box.y2 = clamp_i((int)lrintf(lb_to_out_y(lb, (cy + ltrb[3]) * stride_y)), 0, out_h - 1);
                    if (box.x2 > box.x1 && box.y2 > box.y1) cands.push_back(box);
                }
            }
        }
        run_nms(cands, nms_thresh, dets);
        return true;
    }

    run_nms(cands, nms_thresh, dets);
    return true;
}
