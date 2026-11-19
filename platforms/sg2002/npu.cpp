/* Sophgo SG2002 TPU: thin wrapper around cviruntime (.cvimodel). */
#include "hal/npu.h"

#include <stdio.h>

#include "cviruntime.h"

struct Sg2002Model {
    HalNpuModel pub;
    CVI_MODEL_HANDLE handle;
    CVI_TENSOR *ins;
    CVI_TENSOR *outs;
    int32_t in_n;
    int32_t out_n;
    HalNpuRole role;
};

static HalTensorFmt map_fmt(CVI_FMT fmt) {
    switch (fmt) {
        case CVI_FMT_FP32:  return HAL_FMT_FP32;
        case CVI_FMT_INT8:  return HAL_FMT_INT8;
        case CVI_FMT_UINT8: return HAL_FMT_UINT8;
        case CVI_FMT_BF16:  return HAL_FMT_BF16;
        case CVI_FMT_INT16: return HAL_FMT_INT16;
        default:            return HAL_FMT_OTHER;
    }
}

/* Mirror one runtime tensor into its HAL descriptor. Inputs are written through
 * CVI_NN_TensorPtr(), outputs are read from sys_mem, as the detector always did. */
static void sync_tensor(HalTensor *dst, CVI_TENSOR *src, bool is_input) {
    dst->name = src->name;
    for (int i = 0; i < HAL_TENSOR_MAX_DIMS; i++) {
        dst->dim[i] = (i < CVI_DIM_MAX) ? src->shape.dim[i] : 0;
    }
    dst->dim_size = (int)src->shape.dim_size;
    dst->count = src->count;
    dst->fmt = map_fmt(src->fmt);
    dst->qscale = src->qscale;
    dst->zero_point = src->zero_point;
    dst->data = is_input ? CVI_NN_TensorPtr(src) : (void *)src->sys_mem;
    dst->raw_fmt = (int)src->fmt;
    dst->raw_pixel_format = (int)src->pixel_format;
}

static void sync_all(Sg2002Model *m) {
    for (int32_t i = 0; i < m->in_n; i++) sync_tensor(&m->pub.inputs[i], &m->ins[i], true);
    for (int32_t i = 0; i < m->out_n; i++) sync_tensor(&m->pub.outputs[i], &m->outs[i], false);
}

HalNpuModel *hal_npu_load(const char *path, HalNpuRole role) {
    if (!path) return NULL;
    const bool secondary = (role == HAL_NPU_SECONDARY);

    CVI_MODEL_HANDLE handle = NULL;
    CVI_RC rc = CVI_NN_RegisterModel(path, &handle);
    if (rc != 0 || !handle) {
        if (secondary) fprintf(stderr, "[AI] Secondary CVI_NN_RegisterModel(%s) failed: %d\n", path, rc);
        else fprintf(stderr, "[AI] CVI_NN_RegisterModel(%s) failed: %d\n", path, rc);
        return NULL;
    }

    CVI_TENSOR *ins = NULL;
    CVI_TENSOR *outs = NULL;
    int32_t in_n = 0, out_n = 0;
    rc = CVI_NN_GetInputOutputTensors(handle, &ins, &in_n, &outs, &out_n);
    if (rc != 0 || in_n <= 0 || out_n <= 0) {
        if (secondary) fprintf(stderr, "[AI] Secondary GetInputOutputTensors(%s) failed: %d\n", path, rc);
        else fprintf(stderr, "[AI] GetInputOutputTensors failed: %d\n", rc);
        CVI_NN_CleanupModel(handle);
        return NULL;
    }

    Sg2002Model *m = new Sg2002Model();
    m->handle = handle;
    m->ins = ins;
    m->outs = outs;
    m->in_n = in_n;
    m->out_n = out_n;
    m->role = role;
    m->pub.inputs = new HalTensor[in_n]();
    m->pub.in_num = in_n;
    m->pub.outputs = new HalTensor[out_n]();
    m->pub.out_num = out_n;
    m->pub.priv = m;
    sync_all(m);
    return &m->pub;
}

int hal_npu_forward(HalNpuModel *model) {
    Sg2002Model *m = (Sg2002Model *)model->priv;
    CVI_RC rc = CVI_NN_Forward(m->handle, m->ins, m->in_n, m->outs, m->out_n);
    if (rc != 0) {
        if (m->role == HAL_NPU_PRIMARY) fprintf(stderr, "[AI] CVI_NN_Forward failed: %d\n", rc);
        return rc;
    }
    sync_all(m);
    return 0;
}

void hal_npu_unload(HalNpuModel *model) {
    if (!model) return;
    Sg2002Model *m = (Sg2002Model *)model->priv;
    CVI_NN_CleanupModel(m->handle);
    delete[] m->pub.inputs;
    delete[] m->pub.outputs;
    delete m;
}
