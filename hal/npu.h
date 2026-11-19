#pragma once
/* Neural accelerator HAL: load a model, fill its input tensors, run it, read its outputs.
 *
 * All pre- and post-processing lives in core/ai and only sees HalTensor, so a new chip needs
 * to provide just this file's functions plus a model registry. */
#include <stddef.h>
#include <stdint.h>

enum HalTensorFmt {
    HAL_FMT_FP32 = 0,
    HAL_FMT_INT8,
    HAL_FMT_UINT8,
    HAL_FMT_BF16,
    HAL_FMT_INT16,
    HAL_FMT_OTHER /* anything else; the core treats it as unreadable */
};

#define HAL_TENSOR_MAX_DIMS 6

struct HalTensor {
    const char *name; /* may be NULL */
    int dim[HAL_TENSOR_MAX_DIMS];
    int dim_size;
    size_t count;     /* number of elements */
    HalTensorFmt fmt;
    float qscale;     /* quantisation: real = (stored - zero_point) * qscale for outputs */
    int zero_point;
    void *data;       /* CPU-accessible buffer, valid until the next forward / unload */
    int raw_fmt;          /* the chip's own format id, for log lines only */
    int raw_pixel_format; /* the chip's own pixel format id, for log lines only */
};

struct HalNpuModel {
    HalTensor *inputs;
    int32_t in_num;
    HalTensor *outputs;
    int32_t out_num;
    void *priv; /* platform data */
};

/* Only used to label the platform's log lines. */
enum HalNpuRole { HAL_NPU_PRIMARY = 0, HAL_NPU_SECONDARY = 1 };

/* Returns NULL on failure (the platform logs why). */
HalNpuModel *hal_npu_load(const char *path, HalNpuRole role);
/* Runs the model on the current contents of the input tensors. 0 = success. On success the
 * tensor descriptors (including data pointers) are refreshed. */
int hal_npu_forward(HalNpuModel *m);
void hal_npu_unload(HalNpuModel *m);

/* ---------------- Model registry ----------------
 * Which models this platform ships, in the order reported to the app by "AI LIST". */
int hal_npu_model_count(void);
const char *hal_npu_model_name(int index);
/* Model file for a user-selectable model name, NULL if this platform does not offer it. */
const char *hal_npu_model_path(const char *name);
/* Task advertised through GET_CAPS, or NULL if the installed model files are incomplete. */
const char *hal_npu_installed_model_task(int index);
/* Model file for an internal second stage: "ocr_rec", "hand_landmarks", "emotion_cls". */
const char *hal_npu_aux_model_path(const char *role);
