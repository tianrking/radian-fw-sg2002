#include "core/ai_service/ai_worker.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>
#include <string>
#include <vector>

#include "common/runtime.h"
#include "core/ai/ai_detector.hpp"
#include "core/ai_service/highlights.h"
#include "core/app_state.h"
#include "hal/video.h"

static void clip_publish_snapshot(const AiDetector &det, bool changed) {
    std::string f;
    size_t total = 0;
    std::vector<std::string> labels;
    AiDetector::ClipState state;
    det.clip_info(f, total, labels);
    det.clip_state(state);
    pthread_mutex_lock(&g_ai_mtx);
    g_clip_snap_filter = f;
    g_clip_snap_total = total;
    g_clip_snap_labels.swap(labels);
    g_clip_snap_state = state;
    if (changed) g_clip_rev++;
    pthread_mutex_unlock(&g_ai_mtx);
}

/* Applies one queued request. Sets `changed` when something that is saved to disk changed. */
static bool clip_apply(AiDetector &det, const ClipRequest &r, bool &changed) {
    switch (r.type) {
        case ClipRequest::RELOAD:
            return det.load_clip_prompts(CLIP_PROMPTS_PATH);
        case ClipRequest::FILTER:
            det.set_clip_filter(r.text.c_str());
            return true;
        case ClipRequest::USER_SET:
            if (!det.clip_user_set(r.id, r.text.c_str(), r.embed.data(), (int)r.embed.size())) return false;
            changed = true;
            return true;
        case ClipRequest::USER_DEL:
            if (det.clip_user_del(r.id)) changed = true;
            return true;
        case ClipRequest::USER_CLEAR:
            det.clip_user_clear();
            changed = true;
            return true;
        case ClipRequest::SOURCE:
            det.clip_set_source(r.value != 0.0f);
            changed = true;
            return true;
        case ClipRequest::THRESH:
            det.clip_set_thresh(r.value);
            changed = true;
            return true;
        case ClipRequest::MAP:
            det.clip_set_map(r.value != 0.0f);
            changed = true;
            return true;
        case ClipRequest::SYNC:
            return true;
    }
    return false;
}

void *ai_worker_thread(void *arg) {
    (void)arg;
    AiDetector det;
    det.load_clip_prompts(CLIP_PROMPTS_PATH);
    det.clip_user_load(CLIP_USER_PATH);
    det.load_model(g_ai_model_name, g_ai_model_path);
    clip_publish_snapshot(det, false);

    uint64_t t_stat = now_ms();
    int ai_frames = 0;
    std::vector<DetBox> dets;
    SegMask seg;

    while (g_running) {
        bool reload = false;
        char mname[32], mpath[128];
        bool enabled = false;
        float conf = 0.40f, nms = 0.45f;
        int interval_ms = 40;
        std::deque<ClipRequest> clip_reqs;

        pthread_mutex_lock(&g_ai_mtx);
        enabled = g_ai_enabled;
        reload = g_ai_reload;
        if (reload) {
            snprintf(mname, sizeof(mname), "%s", g_ai_model_name);
            snprintf(mpath, sizeof(mpath), "%s", g_ai_model_path);
            g_ai_reload = false;
        }
        clip_reqs.swap(g_clip_queue);
        conf = g_ai_conf;
        nms = g_ai_nms;
        interval_ms = g_ai_interval_ms;
        pthread_mutex_unlock(&g_ai_mtx);

        /* The model switch comes first: a CLIP INFO sent after AI MODEL must already describe
         * the new model (its cell grid). */
        if (reload) {
            det.load_model(mname, mpath);
            clip_publish_snapshot(det, false);
        }

        if (!clip_reqs.empty()) {
            bool changed = false;
            bool last_ok = true;
            for (size_t i = 0; i < clip_reqs.size(); i++) {
                last_ok = clip_apply(det, clip_reqs[i], changed);
            }
            if (changed && !det.clip_user_save(CLIP_USER_PATH)) {
                fprintf(stderr, "[CLIP] Could not save %s\n", CLIP_USER_PATH);
            }
            clip_publish_snapshot(det, changed);
            pthread_mutex_lock(&g_ai_mtx);
            g_clip_last_ok = last_ok;
            g_clip_done_seq = clip_reqs.back().seq;
            pthread_mutex_unlock(&g_ai_mtx);
        }
        if (!enabled || !det.is_loaded()) {
            g_ai_last_fps = 0.0;
            usleep(50000);
            continue;
        }

        uint64_t t0 = now_ms();
        HalRgbFrame frame;
        if (!hal_video_acquire_ai_frame(&frame, 500)) {
            if (!g_running) break;
            usleep(10000);
            continue;
        }

        double infer_ms = 0.0;
        bool ok = false;
        if (frame.data) {
            ok = det.detect_rgb_packed(frame.data, frame.width, frame.height, frame.stride,
                                       g_out_w, g_out_h,
                                       conf, nms, dets, infer_ms, &seg);
        }
        hal_video_release_ai_frame();

        if (ok) {
            ai_frames++;
            g_ai_last_infer_ms = infer_ms;
            uint64_t ts_now = now_ms();
            for (size_t i = 0; i < dets.size(); i++) {
                record_highlight(ts_now, dets[i].label.c_str(), dets[i].score);
            }

            struct sockaddr_in sub_addr;
            bool do_send = false;
            pthread_mutex_lock(&g_ai_mtx);
            if (g_ai_sub_enabled) {
                sub_addr = g_ai_sub_addr;
                do_send = true;
            }
            pthread_mutex_unlock(&g_ai_mtx);

            if (do_send && g_udp_fd >= 0) {
                std::string json = AiDetector::to_json(now_ms(), det.model_name(),
                                                       g_out_w, g_out_h, infer_ms, dets, &seg);
                sendto(g_udp_fd, json.data(), json.size(), MSG_DONTWAIT,
                       (struct sockaddr *)&sub_addr, sizeof(sub_addr));
            }
        }

        uint64_t now = now_ms();
        if (now - t_stat >= 2000) {
            g_ai_last_fps = (double)ai_frames * 1000.0 / (double)(now - t_stat);
            printf("[AI] model=%s | ai_fps=%.1f | infer=%.1fms | dets=%zu\n",
                   det.model_name(), g_ai_last_fps, g_ai_last_infer_ms, dets.size());
            fflush(stdout);
            ai_frames = 0;
            t_stat = now;
        }

        uint64_t elapsed = now_ms() - t0;
        if (g_running && (int)elapsed < interval_ms) {
            usleep((useconds_t)((interval_ms - (int)elapsed) * 1000));
        }
    }
    det.unload();
    return NULL;
}
