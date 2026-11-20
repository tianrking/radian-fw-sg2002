#pragma once
/* Internal helpers shared by the detector sources. Not part of the public AiDetector API.
 * The hot per-pixel / per-anchor helpers stay "static inline" so they are inlined into each
 * decoder exactly as they were when everything lived in one file. */
#include <stdint.h>
#include <sys/time.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/ai/ai_types.h"
#include "hal/npu.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline int clamp_i(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline float clamp_f(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline double time_ms_now(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1000.0 + (double)tv.tv_usec / 1000.0;
}

static inline float read_tensor_val(const HalTensor *t, size_t idx) {
    if (t->fmt == HAL_FMT_FP32) {
        return ((const float *)t->data)[idx];
    } else if (t->fmt == HAL_FMT_INT8) {
        return (float)((const int8_t *)t->data)[idx] * t->qscale;
    } else if (t->fmt == HAL_FMT_UINT8) {
        return (float)((int)((const uint8_t *)t->data)[idx] - t->zero_point) * t->qscale;
    } else if (t->fmt == HAL_FMT_BF16) {
        uint16_t b = ((const uint16_t *)t->data)[idx];
        uint32_t u = (uint32_t)b << 16;
        float f;
        memcpy(&f, &u, sizeof(f));
        return f;
    } else if (t->fmt == HAL_FMT_INT16) {
        return (float)((const int16_t *)t->data)[idx] * t->qscale;
    }
    return 0.0f;
}

static inline float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

struct Letterbox {
    float scale;
    int new_w;
    int new_h;
    int pad_x;
    int pad_y;
    int out_w;
    int out_h;
    int tw;
    int th;
};

static inline Letterbox make_letterbox(int tw, int th, int out_w, int out_h) {
    Letterbox lb;
    lb.out_w = out_w;
    lb.out_h = out_h;
    lb.tw = tw;
    lb.th = th;
    lb.scale = std::min((float)tw / (float)out_w, (float)th / (float)out_h);
    lb.new_w = std::max(1, (int)lrintf((float)out_w * lb.scale));
    lb.new_h = std::max(1, (int)lrintf((float)out_h * lb.scale));
    lb.pad_x = (tw - lb.new_w) / 2;
    lb.pad_y = (th - lb.new_h) / 2;
    return lb;
}

static inline float lb_to_out_x(const Letterbox &lb, float ix) {
    return (ix - (float)lb.pad_x) / lb.scale;
}

static inline float lb_to_out_y(const Letterbox &lb, float iy) {
    return (iy - (float)lb.pad_y) / lb.scale;
}

static inline void sample_rgb_bilinear(const uint8_t *rgb, int w, int h, int stride,
                                       float sx, float sy, float out_rgb[3]) {
    int x0 = clamp_i((int)floorf(sx), 0, w - 1);
    int y0 = clamp_i((int)floorf(sy), 0, h - 1);
    int x1 = std::min(w - 1, x0 + 1);
    int y1 = std::min(h - 1, y0 + 1);
    float fx = clamp_f(sx - (float)x0, 0.0f, 1.0f);
    float fy = clamp_f(sy - (float)y0, 0.0f, 1.0f);
    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;
    const uint8_t *p00 = rgb + y0 * stride + x0 * 3;
    const uint8_t *p10 = rgb + y0 * stride + x1 * 3;
    const uint8_t *p01 = rgb + y1 * stride + x0 * 3;
    const uint8_t *p11 = rgb + y1 * stride + x1 * 3;
    for (int c = 0; c < 3; c++) {
        out_rgb[c] = w00 * p00[c] + w10 * p10[c] + w01 * p01[c] + w11 * p11[c];
    }
}

static inline float iou_rect(float x1a, float y1a, float x2a, float y2a,
                      float x1b, float y1b, float x2b, float y2b) {
    float ix1 = std::max(x1a, x1b);
    float iy1 = std::max(y1a, y1b);
    float ix2 = std::min(x2a, x2b);
    float iy2 = std::min(y2a, y2b);
    float iw = std::max(0.0f, ix2 - ix1);
    float ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih;
    float area_a = std::max(0.0f, x2a - x1a) * std::max(0.0f, y2a - y1a);
    float area_b = std::max(0.0f, x2b - x1b) * std::max(0.0f, y2b - y1b);
    float uni = area_a + area_b - inter;
    return uni > 0.0f ? (inter / uni) : 0.0f;
}

/* ---- clip_prompts.cpp ---- */
/* Drops an incomplete multi-byte UTF-8 sequence from the end of s. */
void trim_partial_utf8(std::string &s);

/* ---- preprocess.cpp ---- */
void fill_tensor_letterbox(HalTensor *in0, const uint8_t *rgb,
                                  int w, int h, int stride,
                                  const Letterbox &lb, bool nhwc, bool bgr,
                                  const float mean[3], const float scale[3], bool bilinear);

/* ---- post_common.cpp ---- */
void run_nms(std::vector<DetBox> &cands, float nms_thresh, std::vector<DetBox> &out);
void decode_classifier_top3(const HalTensor *o, int out_w, int out_h,
                                   const std::vector<std::string> &labels,
                                   std::vector<DetBox> &dets);

/* ---- post_yolo.cpp ---- */
void decode_yolov5(const HalTensor *outs, int out_num, const Letterbox &lb,
                          float conf_thresh, float nms_thresh,
                          const std::string &single_label, std::vector<DetBox> &dets);
void decode_yolo26(const HalTensor *outs, int out_num, const Letterbox &lb,
                          float conf_thresh, const std::string &single_label,
                          std::vector<DetBox> &dets);
void decode_yolo_obb(const HalTensor *outs, int out_num, const Letterbox &lb,
                            float conf_thresh, float nms_thresh,
                            std::vector<DetBox> &dets);
void build_seg_mask(const HalTensor *tmc, const HalTensor *tproto,
                           int n_anc, const Letterbox &lb,
                           const std::vector<DetBox> &dets, SegMask *seg_out);
void decode_keypoints_post_nms(const HalTensor *tkp, int n_anc, int n_kp,
                                      const Letterbox &lb, std::vector<DetBox> &dets);

/* ---- post_twostage.cpp ---- */
void run_emotion_stage2(HalNpuModel *model2,
                               int in2_w, int in2_h,
                               const uint8_t *rgb, int w, int h, int stride,
                               int out_w, int out_h,
                               std::vector<DetBox> &dets, double &infer_ms);
void decode_hand_pipeline(const HalTensor *outs, int out_num,
                                 HalNpuModel *model2,
                                 int in2_w, int in2_h, bool in2_nhwc,
                                 const std::vector<float> &anchors,
                                 const Letterbox &lb,
                                 const uint8_t *rgb, int w, int h, int stride,
                                 float conf_thresh, float nms_thresh,
                                 std::vector<DetBox> &dets, double &infer_ms);
void decode_ocr_pipeline(const HalTensor *det_out,
                                HalNpuModel *model2,
                                int in2_w, int in2_h,
                                const std::vector<std::string> &keys,
                                const Letterbox &lb,
                                const uint8_t *rgb, int w, int h, int stride,
                                std::vector<DetBox> &dets, double &infer_ms);
