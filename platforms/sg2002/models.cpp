/* Model registry for SG2002: which models this platform offers and the .cvimodel behind each
 * name. The order is the order reported by "AI LIST". */
#include "hal/npu.h"

#include <string.h>

#include "common/paths.h"

struct ModelEntry {
    const char *name;
    const char *path;
};

static const ModelEntry kModels[] = {
    {"yolo11n", OD_MODEL_DIR "/yolo11n_320x224_int8.cvimodel"},
    {"yolo26n", OD_MODEL_DIR "/yolo26n.cvimodel"},
    {"yolov8n", OD_MODEL_DIR "/yolov8n.cvimodel"},
    {"yolov5s", OD_MODEL_DIR "/yolov5s_320x224_int8.cvimodel"},
    {"seg", OD_MODEL_DIR "/yolo11n-seg_320x224_int8.cvimodel"},
    {"pose", OD_MODEL_DIR "/yolo11n-pose_320x224_int8.cvimodel"},
    {"hand", OD_MODEL_DIR "/hand_detector.cvimodel"},
    {"face", OD_MODEL_DIR "/yolov8n_face.cvimodel"},
    {"emotion", OD_MODEL_DIR "/yolov8n_face.cvimodel"},
    {"obb", OD_MODEL_DIR "/yolo11n-obb_320x224_int8.cvimodel"},
    {"ocr", OD_MODEL_DIR "/ch_PP_OCRv3_det_int8.cvimodel"},
    {"qrcode", OD_MODEL_DIR "/yolov8_qr_det_seg_320x224.cvimodel"},
    {"marine", OD_MODEL_DIR "/mobilenet_v2_rgb_224_int8.cvimodel"},
    {"clip", OD_MODEL_DIR "/mobileclip_s0_cells_bf16.cvimodel"},
};

/* Second-stage models used internally by the two-stage pipelines (not user selectable). */
static const ModelEntry kAuxModels[] = {
    {"ocr_rec", OD_MODEL_DIR "/ch_PP_OCRv4_rec_int8.cvimodel"},
    {"hand_landmarks", OD_MODEL_DIR "/hand_landmarks.cvimodel"},
    {"emotion_cls", OD_MODEL_DIR "/face_emotion_bf16.cvimodel"},
};

static const char *lookup(const ModelEntry *tab, size_t n, const char *name) {
    if (!name) return NULL;
    for (size_t i = 0; i < n; i++) {
        if (strcmp(name, tab[i].name) == 0) return tab[i].path;
    }
    return NULL;
}

int hal_npu_model_count(void) {
    return (int)(sizeof(kModels) / sizeof(kModels[0]));
}

const char *hal_npu_model_name(int index) {
    if (index < 0 || index >= hal_npu_model_count()) return NULL;
    return kModels[index].name;
}

const char *hal_npu_model_path(const char *name) {
    return lookup(kModels, sizeof(kModels) / sizeof(kModels[0]), name);
}

const char *hal_npu_aux_model_path(const char *role) {
    return lookup(kAuxModels, sizeof(kAuxModels) / sizeof(kAuxModels[0]), role);
}
