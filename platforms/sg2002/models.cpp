/* Model registry for SG2002: which models this platform offers and the .cvimodel behind each
 * name. The order is the order reported by "AI LIST". */
#include "hal/npu.h"

#include <string.h>
#include <unistd.h>

#include "common/paths.h"

struct ModelEntry {
    const char *name;
    const char *path;
};

struct SelectableModel {
    ModelEntry entry;
    const char *task;
    const char *aux_role;
};

static const SelectableModel kModels[] = {
    {{"yolo11n", OD_MODEL_DIR "/yolo11n_320x224_int8.cvimodel"}, "object_detection", NULL},
    {{"yolo26n", OD_MODEL_DIR "/yolo26n.cvimodel"}, "object_detection", NULL},
    {{"yolov8n", OD_MODEL_DIR "/yolov8n.cvimodel"}, "object_detection", NULL},
    {{"yolov5s", OD_MODEL_DIR "/yolov5s_320x224_int8.cvimodel"}, "object_detection", NULL},
    {{"seg", OD_MODEL_DIR "/yolo11n-seg_320x224_int8.cvimodel"}, "segmentation", NULL},
    {{"pose", OD_MODEL_DIR "/yolo11n-pose_320x224_int8.cvimodel"}, "pose_estimation", NULL},
    {{"hand", OD_MODEL_DIR "/hand_detector.cvimodel"}, "hand_landmarks", "hand_landmarks"},
    {{"face", OD_MODEL_DIR "/yolov8n_face.cvimodel"}, "face_detection", NULL},
    {{"emotion", OD_MODEL_DIR "/yolov8n_face.cvimodel"}, "facial_expression", "emotion_cls"},
    {{"obb", OD_MODEL_DIR "/yolo11n-obb_320x224_int8.cvimodel"}, "oriented_object_detection", NULL},
    {{"ocr", OD_MODEL_DIR "/ch_PP_OCRv3_det_int8.cvimodel"}, "text_recognition", "ocr_rec"},
    {{"qrcode", OD_MODEL_DIR "/yolov8_qr_det_seg_320x224.cvimodel"}, "qr_detection", NULL},
    {{"marine", OD_MODEL_DIR "/mobilenet_v2_rgb_224_int8.cvimodel"}, "image_classification", NULL},
    {{"clip", OD_MODEL_DIR "/mobileclip_s0_cells_bf16.cvimodel"}, "open_vocab_search", NULL},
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
    return kModels[index].entry.name;
}

const char *hal_npu_model_path(const char *name) {
    if (name) {
        for (const auto &model : kModels) {
            if (strcmp(model.entry.name, name) == 0) return model.entry.path;
        }
    }
    return NULL;
}

const char *hal_npu_aux_model_path(const char *role) {
    return lookup(kAuxModels, sizeof(kAuxModels) / sizeof(kAuxModels[0]), role);
}

const char *hal_npu_installed_model_task(int index) {
    if (index < 0 || index >= hal_npu_model_count()) return NULL;
    const SelectableModel &model = kModels[index];
    if (access(model.entry.path, R_OK) != 0) return NULL;
    if (model.aux_role) {
        const char *aux_path = hal_npu_aux_model_path(model.aux_role);
        if (!aux_path || access(aux_path, R_OK) != 0) return NULL;
    }
    return model.task;
}
