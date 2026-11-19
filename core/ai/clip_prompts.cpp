/* MobileCLIP prompt bank: load clip_prompts.bin, filter by category / substring. */
#include "core/ai/ai_detector.hpp"
#include "core/ai/ai_internal.h"

void trim_partial_utf8(std::string &s) {
    /* Drop an incomplete trailing multi-byte UTF-8 sequence (fixed-width field truncation). */
    size_t n = s.size();
    if (n == 0) return;
    size_t i = n;
    int back = 0;
    while (i > 0 && back < 4 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) {
        i--;
        back++;
    }
    if (i == 0) {
        s.clear();
        return;
    }
    unsigned char lead = (unsigned char)s[i - 1];
    int need = 1;
    if (lead >= 0xF0) need = 4;
    else if (lead >= 0xE0) need = 3;
    else if (lead >= 0xC0) need = 2;
    if (lead >= 0x80 && back + 1 < need) s.resize(i - 1);
}

static std::string lower_ascii(const std::string &in) {
    std::string out(in);
    for (size_t i = 0; i < out.size(); i++) {
        char c = out[i];
        if (c >= 'A' && c <= 'Z') out[i] = (char)(c - 'A' + 'a');
    }
    return out;
}

bool AiDetector::load_clip_prompts(const char *bin_path) {
    FILE *fp = fopen(bin_path, "rb");
    if (!fp) {
        fprintf(stderr, "[CLIP] Failed to open prompts: %s\n", bin_path);
        return false;
    }
    char hdr[16];
    if (fread(hdr, 1, sizeof(hdr), fp) != sizeof(hdr) || memcmp(hdr, "CLIP", 4) != 0) {
        fprintf(stderr, "[CLIP] Bad header/magic in %s\n", bin_path);
        fclose(fp);
        return false;
    }
    uint32_t count = 0, dim = 0;
    float logit_scale = 0.0f;
    memcpy(&count, hdr + 4, 4);
    memcpy(&dim, hdr + 8, 4);
    memcpy(&logit_scale, hdr + 12, 4);
    if (count == 0 || count > 4096 || dim == 0 || dim > 4096 ||
        !(logit_scale > 0.0f && logit_scale < 1000.0f)) {
        fprintf(stderr, "[CLIP] Invalid header count=%u dim=%u logit_scale=%.3f\n",
                (unsigned)count, (unsigned)dim, logit_scale);
        fclose(fp);
        return false;
    }

    std::vector<ClipPrompt> loaded;
    loaded.reserve(count);
    std::vector<char> rec(32 + 96);
    for (uint32_t i = 0; i < count; i++) {
        ClipPrompt p;
        p.embed.resize(dim);
        if (fread(rec.data(), 1, rec.size(), fp) != rec.size() ||
            fread(p.embed.data(), sizeof(float), dim, fp) != dim) {
            fprintf(stderr, "[CLIP] Truncated prompts file at record %u/%u\n",
                    (unsigned)i, (unsigned)count);
            fclose(fp);
            return false;
        }
        p.category.assign(rec.data(), strnlen(rec.data(), 32));
        p.label.assign(rec.data() + 32, strnlen(rec.data() + 32, 96));
        trim_partial_utf8(p.category);
        trim_partial_utf8(p.label);
        loaded.push_back(std::move(p));
    }
    fclose(fp);

    clip_prompts_.swap(loaded);
    clip_dim_ = (int)dim;
    clip_logit_scale_ = logit_scale;
    set_clip_filter(clip_filter_.c_str());
    printf("[CLIP] Loaded %zu prompts dim=%d logit_scale=%.2f from %s (filter=%s active=%zu)\n",
           clip_prompts_.size(), clip_dim_, clip_logit_scale_, bin_path,
           clip_filter_.c_str(), clip_active_.size());
    fflush(stdout);
    return true;
}

void AiDetector::set_clip_filter(const char *filter) {
    std::string f = filter ? filter : "";
    while (!f.empty() && (f.back() == ' ' || f.back() == '\t' || f.back() == '\r' || f.back() == '\n')) f.pop_back();
    size_t b = 0;
    while (b < f.size() && (f[b] == ' ' || f[b] == '\t')) b++;
    f = f.substr(b);
    std::string lf = lower_ascii(f);
    bool all = lf.empty() || lf == "all";
    clip_filter_ = all ? "all" : f;

    clip_active_.clear();
    for (size_t i = 0; i < clip_prompts_.size(); i++) {
        const ClipPrompt &p = clip_prompts_[i];
        bool match = false;
        if (all) {
            match = true;
        } else if (lf == "underwater" || lf == "daily") {
            match = (lower_ascii(p.category) == lf);
        } else {
            match = (lower_ascii(p.category).find(lf) != std::string::npos) ||
                    (lower_ascii(p.label).find(lf) != std::string::npos);
        }
        if (match) clip_active_.push_back((int)i);
    }
}

void AiDetector::clip_info(std::string &filter, size_t &total, std::vector<std::string> &labels) const {
    filter = clip_filter_;
    total = clip_prompts_.size();
    labels.clear();
    labels.reserve(clip_active_.size());
    for (size_t k = 0; k < clip_active_.size(); k++) {
        labels.push_back(clip_prompts_[(size_t)clip_active_[k]].label);
    }
}
