/* Input tensor fill: letterbox resize + normalisation + quantisation. */
#include "core/ai/ai_detector.hpp"
#include "core/ai/ai_internal.h"

void fill_tensor_letterbox(HalTensor *in0, const uint8_t *rgb,
                                  int w, int h, int stride,
                                  const Letterbox &lb, bool nhwc, bool bgr,
                                  const float mean[3], const float scale[3], bool bilinear) {
    int tw = lb.tw;
    int th = lb.th;
    int hw = tw * th;
    int x_end = lb.pad_x + lb.new_w;
    int y_end = lb.pad_y + lb.new_h;

    if (in0->fmt == HAL_FMT_INT8) {
        int8_t *dst = (int8_t *)in0->data;
        float qscale = (in0->qscale > 0.0f) ? in0->qscale : 127.0f;
        if (nhwc) {
            for (int y = 0; y < th; y++) {
                int8_t *d = dst + y * tw * 3;
                if (y < lb.pad_y || y >= y_end) {
                    memset(d, 0, (size_t)tw * 3);
                    continue;
                }
                float ny = (float)(y - lb.pad_y) / (float)lb.new_h;
                int sy = clamp_i((int)(ny * (float)h), 0, h - 1);
                const uint8_t *src = rgb + sy * stride;
                for (int x = 0; x < tw; x++) {
                    if (x < lb.pad_x || x >= x_end) {
                        d[x * 3 + 0] = 0;
                        d[x * 3 + 1] = 0;
                        d[x * 3 + 2] = 0;
                    } else {
                        float nx = (float)(x - lb.pad_x) / (float)lb.new_w;
                        int sx = clamp_i((int)(nx * (float)w), 0, w - 1);
                        const uint8_t *sp = src + sx * 3;
                        for (int c = 0; c < 3; c++) {
                            float val = (float)sp[bgr ? (2 - c) : c];
                            int q = (int)lrintf((val - mean[c]) * scale[c] * qscale);
                            d[x * 3 + c] = (int8_t)clamp_i(q, -128, 127);
                        }
                    }
                }
            }
        } else {
            int8_t *d0 = dst;
            int8_t *d1 = dst + hw;
            int8_t *d2 = dst + 2 * hw;
            for (int y = 0; y < th; y++) {
                int row = y * tw;
                if (y < lb.pad_y || y >= y_end) {
                    memset(d0 + row, 0, (size_t)tw);
                    memset(d1 + row, 0, (size_t)tw);
                    memset(d2 + row, 0, (size_t)tw);
                    continue;
                }
                float ny = (float)(y - lb.pad_y) / (float)lb.new_h;
                int sy = clamp_i((int)(ny * (float)h), 0, h - 1);
                const uint8_t *src = rgb + sy * stride;
                for (int x = 0; x < tw; x++) {
                    int idx = row + x;
                    if (x < lb.pad_x || x >= x_end) {
                        d0[idx] = 0;
                        d1[idx] = 0;
                        d2[idx] = 0;
                    } else {
                        float nx = (float)(x - lb.pad_x) / (float)lb.new_w;
                        int sx = clamp_i((int)(nx * (float)w), 0, w - 1);
                        const uint8_t *sp = src + sx * 3;
                        float v0 = (float)sp[bgr ? 2 : 0];
                        float v1 = (float)sp[1];
                        float v2 = (float)sp[bgr ? 0 : 2];
                        d0[idx] = (int8_t)clamp_i((int)lrintf((v0 - mean[0]) * scale[0] * qscale), -128, 127);
                        d1[idx] = (int8_t)clamp_i((int)lrintf((v1 - mean[1]) * scale[1] * qscale), -128, 127);
                        d2[idx] = (int8_t)clamp_i((int)lrintf((v2 - mean[2]) * scale[2] * qscale), -128, 127);
                    }
                }
            }
        }
    } else if (in0->fmt == HAL_FMT_UINT8) {
        uint8_t *dst = (uint8_t *)in0->data;
        uint8_t zp = (uint8_t)clamp_i(in0->zero_point, 0, 255);
        float qscale = (in0->qscale > 0.0f) ? in0->qscale : 255.0f;
        for (int y = 0; y < th; y++) {
            float ny = (float)(y - lb.pad_y) / (float)lb.new_h;
            int sy = (y >= lb.pad_y && y < y_end) ? clamp_i((int)(ny * (float)h), 0, h - 1) : -1;
            const uint8_t *src = (sy >= 0) ? (rgb + sy * stride) : nullptr;
            for (int x = 0; x < tw; x++) {
                bool inside = (src != nullptr && x >= lb.pad_x && x < x_end);
                uint8_t vals[3] = {zp, zp, zp};
                if (inside) {
                    float nx = (float)(x - lb.pad_x) / (float)lb.new_w;
                    int sx = clamp_i((int)(nx * (float)w), 0, w - 1);
                    const uint8_t *sp = src + sx * 3;
                    for (int c = 0; c < 3; c++) {
                        float v = (float)sp[bgr ? (2 - c) : c];
                        int q = (int)lrintf((v - mean[c]) * scale[c] * qscale) + in0->zero_point;
                        vals[c] = (uint8_t)clamp_i(q, 0, 255);
                    }
                }
                if (nhwc) {
                    int off = (y * tw + x) * 3;
                    dst[off + 0] = vals[0];
                    dst[off + 1] = vals[1];
                    dst[off + 2] = vals[2];
                } else {
                    int idx = y * tw + x;
                    dst[idx] = vals[0];
                    dst[hw + idx] = vals[1];
                    dst[2 * hw + idx] = vals[2];
                }
            }
        }
    } else {
        float *dst = (float *)in0->data;
        for (int y = 0; y < th; y++) {
            float ny = (float)(y - lb.pad_y) / (float)lb.new_h;
            int sy = (y >= lb.pad_y && y < y_end) ? clamp_i((int)(ny * (float)h), 0, h - 1) : -1;
            const uint8_t *src = (sy >= 0) ? (rgb + sy * stride) : nullptr;
            for (int x = 0; x < tw; x++) {
                bool inside = (src != nullptr && x >= lb.pad_x && x < x_end);
                float vals[3] = {0.0f, 0.0f, 0.0f};
                if (inside) {
                    float nx = (float)(x - lb.pad_x) / (float)lb.new_w;
                    int sx = clamp_i((int)(nx * (float)w), 0, w - 1);
                    const uint8_t *sp = src + sx * 3;
                    float pix[3];
                    if (bilinear) {
                        const float fx = (x - lb.pad_x + 0.5f) * w / lb.new_w - 0.5f;
                        const float fy = (y - lb.pad_y + 0.5f) * h / lb.new_h - 0.5f;
                        sample_rgb_bilinear(rgb, w, h, stride, fx, fy, pix);
                    } else {
                        for (int c = 0; c < 3; c++) pix[c] = sp[c];
                    }
                    for (int c = 0; c < 3; c++) vals[c] = (pix[bgr ? 2 - c : c] - mean[c]) * scale[c];
                }
                if (nhwc) {
                    int off = (y * tw + x) * 3;
                    dst[off + 0] = vals[0];
                    dst[off + 1] = vals[1];
                    dst[off + 2] = vals[2];
                } else {
                    int idx = y * tw + x;
                    dst[idx] = vals[0];
                    dst[hw + idx] = vals[1];
                    dst[2 * hw + idx] = vals[2];
                }
            }
        }
    }
}
