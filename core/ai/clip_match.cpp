/* Open-vocabulary matching: the runtime user prompt set and the scoring of one frame against
 * the active prompts (similarity, rough region, per-cell map). */
#include "core/ai/ai_detector.hpp"
#include "core/ai/ai_internal.h"

/* ======================================================================================
 * User prompt set: text embeddings pushed at runtime (the text encoder lives on the client).
 * ====================================================================================== */

static std::string clip_clean_label(const char *label) {
    std::string s = label ? label : "";
    for (size_t i = 0; i < s.size(); i++) {
        if ((unsigned char)s[i] < 0x20) s[i] = 0x20;
    }
    if (s.size() > (size_t)AiDetector::kClipLabelMax) {
        s.resize((size_t)AiDetector::kClipLabelMax);
        trim_partial_utf8(s);
    }
    return s;
}

bool AiDetector::clip_user_set(uint32_t id, const char *label, const float *embed, int dim) {
    if (!embed || dim != clip_dim_ || dim <= 0) return false;
    double nrm = 0.0;
    for (int i = 0; i < dim; i++) nrm += (double)embed[i] * (double)embed[i];
    if (!(nrm > 1e-12)) return false;
    float inv = (float)(1.0 / sqrt(nrm));

    ClipPrompt *slot = nullptr;
    for (size_t i = 0; i < clip_user_.size(); i++) {
        if (clip_user_[i].id == id) slot = &clip_user_[i];
    }
    if (!slot) {
        if (clip_user_.size() >= (size_t)kClipMaxUser) return false;
        clip_user_.push_back(ClipPrompt());
        slot = &clip_user_.back();
        slot->id = id;
        slot->category = "user";
    }
    slot->label = clip_clean_label(label);
    slot->embed.resize((size_t)dim);
    for (int i = 0; i < dim; i++) slot->embed[(size_t)i] = embed[i] * inv;
    return true;
}

bool AiDetector::clip_user_del(uint32_t id) {
    for (size_t i = 0; i < clip_user_.size(); i++) {
        if (clip_user_[i].id == id) {
            clip_user_.erase(clip_user_.begin() + (long)i);
            return true;
        }
    }
    return false;
}

void AiDetector::clip_user_clear() {
    clip_user_.clear();
}

void AiDetector::clip_set_source(bool user) {
    clip_use_user_ = user;
}

void AiDetector::clip_set_thresh(float cosine) {
    if (!(cosine == cosine)) return; /* NaN */
    clip_thresh_ = clamp_f(cosine, 0.05f, 0.50f);
}

void AiDetector::clip_set_map(bool on) {
    clip_map_ = on;
}

void AiDetector::clip_set_top(int n) {
    clip_top_ = clamp_i(n, 1, 64);
}

void AiDetector::clip_state(ClipState &s) const {
    const bool clip_loaded = loaded_ && model_name_ == "clip";
    s.user = clip_use_user_;
    s.thresh = clip_thresh_;
    s.map = clip_map_;
    s.grid_w = clip_loaded ? clip_grid_w_ : 0;
    s.grid_h = clip_loaded ? clip_grid_h_ : 0;
    s.dim = clip_dim_;
    s.n_bank = clip_prompts_.size();
    s.n_bank_active = clip_active_.size();
    s.user_ids.clear();
    s.user_labels.clear();
    for (size_t i = 0; i < clip_user_.size(); i++) {
        s.user_ids.push_back(clip_user_[i].id);
        s.user_labels.push_back(clip_user_[i].label);
    }
}

/* State file, little-endian:
 *   "CLPU", u32 version (1), u32 count, u32 dim, u32 flags (bit0 user source, bit1 map),
 *   f32 threshold, then count x { u32 id; char label[96]; f32 embed[dim]; } */
bool AiDetector::clip_user_load(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    char hdr[24];
    uint32_t version = 0, count = 0, dim = 0, flags = 0;
    float thresh = 0.0f;
    bool ok = fread(hdr, 1, sizeof(hdr), fp) == sizeof(hdr) && memcmp(hdr, "CLPU", 4) == 0;
    if (ok) {
        memcpy(&version, hdr + 4, 4);
        memcpy(&count, hdr + 8, 4);
        memcpy(&dim, hdr + 12, 4);
        memcpy(&flags, hdr + 16, 4);
        memcpy(&thresh, hdr + 20, 4);
        ok = (version == 1 && count <= (uint32_t)kClipMaxUser && dim == (uint32_t)clip_dim_);
    }
    std::vector<ClipPrompt> loaded;
    std::vector<char> rec(4 + 96);
    for (uint32_t i = 0; ok && i < count; i++) {
        ClipPrompt p;
        p.embed.resize(dim);
        if (fread(rec.data(), 1, rec.size(), fp) != rec.size() ||
            fread(p.embed.data(), sizeof(float), dim, fp) != dim) {
            ok = false;
            break;
        }
        memcpy(&p.id, rec.data(), 4);
        p.label.assign(rec.data() + 4, strnlen(rec.data() + 4, 96));
        trim_partial_utf8(p.label);
        p.category = "user";
        loaded.push_back(std::move(p));
    }
    fclose(fp);
    if (!ok) {
        fprintf(stderr, "[CLIP] Ignoring unreadable user prompt file %s\n", path);
        return false;
    }
    clip_user_.swap(loaded);
    clip_use_user_ = (flags & 1u) != 0;
    clip_map_ = (flags & 2u) != 0;
    clip_set_thresh(thresh);
    printf("[CLIP] Restored %zu user prompts from %s (source=%s thresh=%.3f map=%d)\n",
           clip_user_.size(), path, clip_use_user_ ? "user" : "bank", clip_thresh_, clip_map_ ? 1 : 0);
    fflush(stdout);
    return true;
}

bool AiDetector::clip_user_save(const char *path) const {
    std::string tmp = std::string(path) + ".tmp";
    FILE *fp = fopen(tmp.c_str(), "wb");
    if (!fp) return false;
    uint32_t version = 1, count = (uint32_t)clip_user_.size(), dim = (uint32_t)clip_dim_;
    uint32_t flags = (clip_use_user_ ? 1u : 0u) | (clip_map_ ? 2u : 0u);
    bool ok = fwrite("CLPU", 1, 4, fp) == 4 && fwrite(&version, 4, 1, fp) == 1 &&
              fwrite(&count, 4, 1, fp) == 1 && fwrite(&dim, 4, 1, fp) == 1 &&
              fwrite(&flags, 4, 1, fp) == 1 && fwrite(&clip_thresh_, 4, 1, fp) == 1;
    for (size_t i = 0; ok && i < clip_user_.size(); i++) {
        const ClipPrompt &p = clip_user_[i];
        char label[96];
        memset(label, 0, sizeof(label));
        memcpy(label, p.label.data(), std::min(p.label.size(), sizeof(label) - 1));
        ok = fwrite(&p.id, 4, 1, fp) == 1 && fwrite(label, 1, sizeof(label), fp) == sizeof(label) &&
             p.embed.size() == (size_t)dim && fwrite(p.embed.data(), sizeof(float), dim, fp) == dim;
    }
    ok = (fclose(fp) == 0) && ok;
    if (ok) ok = (rename(tmp.c_str(), path) == 0);
    if (!ok) remove(tmp.c_str());
    return ok;
}

/* ======================================================================================
 * Scoring one frame against the active prompt set.
 * ====================================================================================== */
void AiDetector::decode_clip(const HalTensor *o, int out_w, int out_h, std::vector<DetBox> &dets) {
    const int dim = clip_dim_;
    if (dim <= 0 || o->count == 0 || (o->count % (size_t)dim) != 0) return;
    const int cells = (int)(o->count / (size_t)dim);
    int gw = 1, gh = 1;
    if (cells > 1) {
        if (o->dim_size != 4 || o->dim[1] != dim || o->dim[2] * o->dim[3] != cells || cells > 256) return;
        gh = o->dim[2];
        gw = o->dim[3];
    }

    std::vector<const ClipPrompt *> act;
    if (clip_use_user_) {
        for (size_t i = 0; i < clip_user_.size(); i++) act.push_back(&clip_user_[i]);
    } else {
        for (size_t i = 0; i < clip_active_.size(); i++) act.push_back(&clip_prompts_[(size_t)clip_active_[i]]);
    }
    if (act.empty()) return;

    /* The tensor is channel-major (channel * cells + cell). Re-pack cell-major and normalise
     * every cell; a pooled-only model is simply the one-cell case. */
    clip_cells_.resize((size_t)cells * (size_t)dim);
    const bool f32 = (o->fmt == HAL_FMT_FP32);
    const float *src = f32 ? (const float *)o->data : nullptr;
    for (int c = 0; c < dim; c++) {
        size_t base = (size_t)c * (size_t)cells;
        for (int k = 0; k < cells; k++) {
            clip_cells_[(size_t)k * dim + c] = f32 ? src[base + k] : read_tensor_val(o, base + k);
        }
    }
    for (int k = 0; k < cells; k++) {
        float *v = &clip_cells_[(size_t)k * dim];
        double nrm = 0.0;
        for (int c = 0; c < dim; c++) nrm += (double)v[c] * (double)v[c];
        float inv = (nrm > 1e-12) ? (float)(1.0 / sqrt(nrm)) : 0.0f;
        for (int c = 0; c < dim; c++) v[c] *= inv;
    }

    struct Hit {
        size_t idx;
        float sim;
        std::vector<float> cosv;
    };
    std::vector<Hit> hits;
    std::vector<float> cosv((size_t)cells);
    for (size_t i = 0; i < act.size(); i++) {
        const std::vector<float> &e = act[i]->embed;
        if (e.size() != (size_t)dim) continue;
        float best[3] = {-2.0f, -2.0f, -2.0f};
        for (int k = 0; k < cells; k++) {
            const float *v = &clip_cells_[(size_t)k * dim];
            float dot = 0.0f;
            for (int c = 0; c < dim; c++) dot += v[c] * e[(size_t)c];
            cosv[(size_t)k] = dot;
            if (dot > best[0]) {
                best[2] = best[1];
                best[1] = best[0];
                best[0] = dot;
            } else if (dot > best[1]) {
                best[2] = best[1];
                best[1] = dot;
            } else if (dot > best[2]) {
                best[2] = dot;
            }
        }
        int nb = std::min(3, cells);
        float sim = 0.0f;
        for (int b = 0; b < nb; b++) sim += best[b];
        sim /= (float)nb;
        if (sim >= clip_thresh_) {
            Hit h;
            h.idx = i;
            h.sim = sim;
            h.cosv = cosv;
            hits.push_back(std::move(h));
        }
    }
    std::sort(hits.begin(), hits.end(), [](const Hit &a, const Hit &b) { return a.sim > b.sim; });
    if (hits.size() > (size_t)clip_top_) hits.resize((size_t)clip_top_);

    for (size_t t = 0; t < hits.size(); t++) {
        const Hit &h = hits[t];
        const ClipPrompt &p = *act[h.idx];
        DetBox box;
        box.cls = clip_use_user_ ? (int)p.id : clip_active_[h.idx];
        box.label = p.label;
        box.sim = h.sim;
        /* Fixed similarity meter: 0.10 reads 0 %, 0.34 reads 100 %. */
        box.score = clamp_f((h.sim - 0.10f) / 0.24f, 0.0f, 1.0f);

        if (cells > 1) {
            /* Rough region: the cells connected to the best cell that are nearly as similar. */
            int peak = 0;
            for (int k = 1; k < cells; k++) {
                if (h.cosv[(size_t)k] > h.cosv[(size_t)peak]) peak = k;
            }
            float keep = std::max(h.cosv[(size_t)peak] - 0.06f, clip_thresh_ - 0.03f);
            std::vector<uint8_t> seen((size_t)cells, 0);
            std::vector<int> stack;
            stack.push_back(peak);
            seen[(size_t)peak] = 1;
            int x0 = peak % gw, x1 = x0, y0 = peak / gw, y1 = y0;
            while (!stack.empty()) {
                int cur = stack.back();
                stack.pop_back();
                int cx = cur % gw, cy = cur / gw;
                x0 = std::min(x0, cx);
                x1 = std::max(x1, cx);
                y0 = std::min(y0, cy);
                y1 = std::max(y1, cy);
                const int nx[4] = {cx - 1, cx + 1, cx, cx};
                const int ny[4] = {cy, cy, cy - 1, cy + 1};
                for (int d = 0; d < 4; d++) {
                    if (nx[d] < 0 || nx[d] >= gw || ny[d] < 0 || ny[d] >= gh) continue;
                    int n = ny[d] * gw + nx[d];
                    if (!seen[(size_t)n] && h.cosv[(size_t)n] >= keep) {
                        seen[(size_t)n] = 1;
                        stack.push_back(n);
                    }
                }
            }
            box.x1 = clamp_i(x0 * out_w / gw, 0, out_w - 1);
            box.y1 = clamp_i(y0 * out_h / gh, 0, out_h - 1);
            box.x2 = clamp_i((x1 + 1) * out_w / gw - 1, 0, out_w - 1);
            box.y2 = clamp_i((y1 + 1) * out_h / gh - 1, 0, out_h - 1);

            if (clip_map_) {
                /* One hex digit per cell, row by row from the top-left. Level 0 is clearly
                 * below the threshold, 15 is 0.10 above it. */
                static const char kHex[] = "0123456789abcdef";
                char head[16];
                snprintf(head, sizeof(head), "%dx%d:", gw, gh);
                box.map = head;
                const float lo = clip_thresh_ - 0.06f;
                for (int k = 0; k < cells; k++) {
                    int lv = clamp_i((int)lrintf((h.cosv[(size_t)k] - lo) / 0.16f * 15.0f), 0, 15);
                    box.map += kHex[lv];
                }
            }
        }
        dets.push_back(box);
    }
}
