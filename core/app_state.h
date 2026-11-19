#pragma once
/* Runtime state shared between the control thread, the AI worker and the main encode loop.
 * Locking rules are unchanged from the single-file firmware:
 *   g_udp_mtx : UDP-TS push target, camera preset, exposure and enhancement settings
 *   g_ai_mtx  : AI on/off, model selection, thresholds, CLIP requests, highlights, encoder stats
 * The *_last_* statistics are written by one thread and read without a lock. */
#include <netinet/in.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <deque>
#include <string>
#include <vector>

#include "common/paths.h"
#include "core/ai/ai_detector.hpp"

/* ---------------- UDP-TS push target + camera tuning (g_udp_mtx) ---------------- */
extern pthread_mutex_t g_udp_mtx;
extern int g_udp_fd;
extern struct sockaddr_in g_udp_addr;
extern bool g_udp_enabled;
extern bool g_udp_dynamic;
extern bool g_udp_wait_idr;
extern uint64_t g_udp_last_hb_ms;
extern int g_ctrl_fd;
extern char g_cam_preset[16];
extern int g_wb_k;
extern int g_ev_x10;
extern int g_shutter_us;
extern int g_iso_max;
extern int g_enh_aqua, g_enh_dehaze, g_enh_dnr, g_enh_eis, g_enh_horizon;

/* ---------------- AI detection state (g_ai_mtx) ---------------- */
extern pthread_mutex_t g_ai_mtx;
extern volatile bool g_ai_enabled;
extern volatile bool g_ai_reload;

/* Open-vocabulary (CLIP) control: the UDP thread queues requests, ai_worker_thread (sole owner
 * of AiDetector) applies the whole queue between two inferences, then publishes a snapshot
 * that the UDP thread answers CLIP LIST / CLIP INFO from. */
#define CLIP_PROMPTS_PATH OD_MODEL_DIR "/clip_prompts.bin"
#define CLIP_USER_PATH OD_MODEL_DIR "/clip_user.bin"
#define CLIP_QUEUE_MAX 96

struct ClipRequest {
    enum Type { RELOAD, FILTER, USER_SET, USER_DEL, USER_CLEAR, SOURCE, THRESH, MAP, SYNC };
    Type type = SYNC;
    unsigned seq = 0;
    std::string text;         /* FILTER: the filter, USER_SET: the label */
    uint32_t id = 0;          /* USER_SET / USER_DEL */
    std::vector<float> embed; /* USER_SET */
    float value = 0.0f;       /* THRESH: cosine, SOURCE / MAP: 0 or 1 */
};
extern std::deque<ClipRequest> g_clip_queue;
extern unsigned g_clip_req_seq;  /* sequence number of the newest queued request */
extern unsigned g_clip_done_seq; /* sequence number of the newest applied request */
extern bool g_clip_last_ok;      /* outcome of request g_clip_done_seq */
extern std::string g_clip_snap_filter;
extern size_t g_clip_snap_total;
extern std::vector<std::string> g_clip_snap_labels;
extern AiDetector::ClipState g_clip_snap_state;
extern unsigned g_clip_rev; /* bumped whenever the user set, source, threshold or map changes */

extern char g_ai_model_name[32];
extern char g_ai_model_path[128];
extern char g_ai_mode[16];
extern float g_ai_conf;
extern float g_ai_nms;
extern int g_ai_interval_ms;
extern struct sockaddr_in g_ai_sub_addr;
extern bool g_ai_sub_enabled;
extern double g_ai_last_infer_ms;
extern double g_ai_last_fps;
extern double g_stream_last_fps;
extern double g_stream_last_kbps;
extern int g_out_w;
extern int g_out_h;
extern int g_bitrate_kbps;
extern int g_gop;
extern char g_isp_preset[16];
