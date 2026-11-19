#pragma once
/* AiDetector: loads one model (plus an optional second stage) and turns an RGB frame into
 * detections. Chip-independent: it talks to the accelerator only through hal/npu.h. */
#include <stdint.h>
#include <string>
#include <vector>

#include "core/ai/ai_types.h"

struct HalNpuModel;
struct HalTensor;

class AiDetector {
public:
    AiDetector();
    ~AiDetector();

    bool load_model(const char *name, const char *path);
    bool load_labels(const char *txt_path, bool preserve_whitespace = false);
    void unload();

    bool is_loaded() const { return loaded_; }
    int input_width() const { return in_w_; }
    int input_height() const { return in_h_; }
    const char *model_name() const { return model_name_.c_str(); }

    bool detect_rgb_packed(const uint8_t *rgb, int w, int h, int stride,
                           int out_w, int out_h,
                           float conf_thresh, float nms_thresh,
                           std::vector<DetBox> &dets, double &infer_ms,
                           SegMask *seg_out = nullptr);

    /* ---- MobileCLIP open-vocabulary prompts (<model dir>/clip_prompts.bin) ----
     * Little-endian: "CLIP", u32 count, u32 dim, f32 logit_scale, then count x
     * { char category[32]; char label[96]; float embed[dim]; }  (L2-normalized embeds).
     * Prompts survive load_model()/unload() so they can be reloaded independently. */
    bool load_clip_prompts(const char *bin_path);
    /* "all"/"" = every prompt; "underwater"/"daily" = category match;
     * anything else = case-insensitive substring over category/label. */
    void set_clip_filter(const char *filter);
    /* total = all loaded prompts, labels = labels of the currently active (filtered) prompts. */
    void clip_info(std::string &filter, size_t &total, std::vector<std::string> &labels) const;

    /* ---- Open-vocabulary matching (model "clip") ----
     * Two prompt sets exist: the built-in bank above, and a user set that a client pushes at
     * runtime as ready-made text embeddings. clip_set_source() selects which one is scored.
     *
     * A prompt is reported when its similarity reaches the threshold. With a model that
     * outputs one embedding per grid cell, the similarity is the mean of the three best
     * cells (so a small object counts as much as a large one) and each result also carries a
     * rough region; with a pooled-only model it is the whole-frame cosine and there is no
     * region. */
    static const int kClipMaxUser = 32;
    static const int kClipLabelMax = 95; /* bytes, without the terminator */

    /* Adds the prompt, or replaces the one with the same id. False if the set is full, the
     * dimension does not match the bank, or the vector is all zero. */
    bool clip_user_set(uint32_t id, const char *label, const float *embed, int dim);
    bool clip_user_del(uint32_t id); /* false if there was no such id */
    void clip_user_clear();
    void clip_set_source(bool user);
    void clip_set_thresh(float cosine); /* clamped to 0.05 .. 0.50 */
    void clip_set_map(bool on);         /* attach the per-cell similarity map to each result */
    void clip_set_top(int n);           /* how many results at most, 1 .. 64 (default 5) */

    struct ClipState {
        bool user = false;
        float thresh = 0.0f;
        bool map = false;
        int grid_w = 0; /* cell grid of the loaded clip model, 0 if it is not loaded */
        int grid_h = 0;
        int dim = 0;
        size_t n_bank = 0;
        size_t n_bank_active = 0;
        std::vector<uint32_t> user_ids;
        std::vector<std::string> user_labels;
    };
    void clip_state(ClipState &s) const;

    /* The user set, source, threshold and map switch survive a restart in this file. */
    bool clip_user_load(const char *path);
    bool clip_user_save(const char *path) const;

    static std::string escape_json(const std::string &in);
    static std::string to_json(uint64_t ts_ms, const char *model,
                               int out_w, int out_h, double infer_ms,
                               const std::vector<DetBox> &dets,
                               const SegMask *seg = nullptr);
    static const char *coco_label(int cls_id);

private:
    bool load_secondary_model(const char *path);
    bool load_hand_anchors(const char *csv_path);

    HalNpuModel *model_ = nullptr;
    HalTensor *inputs_ = nullptr;
    HalTensor *outputs_ = nullptr;
    int32_t in_num_ = 0;
    int32_t out_num_ = 0;
    int in_w_ = 320;
    int in_h_ = 224;
    bool in_nhwc_ = false;
    bool in_bgr_ = false;
    float mean_[3] = {0.0f, 0.0f, 0.0f};
    float scale_[3] = {1.0f / 255.0f, 1.0f / 255.0f, 1.0f / 255.0f};

    HalNpuModel *model2_ = nullptr; /* second stage: emotion / hand landmarks / OCR recognition */
    int in2_w_ = 0;
    int in2_h_ = 0;
    bool in2_nhwc_ = false;

    bool loaded_ = false;
    std::string model_name_ = "yolo11n";
    std::string single_label_ = "obj";
    std::vector<std::string> custom_labels_;
    std::vector<float> hand_anchors_;

    struct ClipPrompt {
        std::string category;
        std::string label;
        std::vector<float> embed;
        uint32_t id = 0; /* user prompts only */
    };
    void decode_clip(const HalTensor *out, int out_w, int out_h, std::vector<DetBox> &dets);

    std::vector<ClipPrompt> clip_prompts_;
    std::vector<int> clip_active_;
    std::string clip_filter_ = "all";
    int clip_dim_ = 512;
    float clip_logit_scale_ = 30.0f;

    std::vector<ClipPrompt> clip_user_;
    bool clip_use_user_ = false;
    float clip_thresh_ = 0.19f;
    bool clip_map_ = false;
    int clip_top_ = 5;
    int clip_grid_w_ = 0;
    int clip_grid_h_ = 0;
    std::vector<float> clip_cells_; /* scratch: L2-normalised cell embeddings, cell-major */
};
