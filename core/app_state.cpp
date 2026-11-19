#include "core/app_state.h"

/* ---------------- UDP-TS push target + camera tuning (g_udp_mtx) ---------------- */
int g_udp_fd = -1;
struct sockaddr_in g_udp_addr;
bool g_udp_enabled = false;
bool g_udp_dynamic = false;
bool g_udp_wait_idr = false;
uint64_t g_udp_last_hb_ms = 0;
pthread_mutex_t g_udp_mtx = PTHREAD_MUTEX_INITIALIZER;
int g_ctrl_fd = -1;
char g_cam_preset[16] = "WIDE";
int g_wb_k = 0;
int g_ev_x10 = 0;
int g_shutter_us = 16667;
int g_iso_max = 1600;
int g_enh_aqua = 0, g_enh_dehaze = 0, g_enh_dnr = 0, g_enh_eis = 0, g_enh_horizon = 0;

/* ---------------- AI Detection State & Thread ---------------- */
pthread_mutex_t g_ai_mtx = PTHREAD_MUTEX_INITIALIZER;
volatile bool g_ai_enabled = false;
volatile bool g_ai_reload = false;

/* Open-vocabulary (CLIP) control: see app_state.h. */
std::deque<ClipRequest> g_clip_queue;
unsigned g_clip_req_seq = 0;
unsigned g_clip_done_seq = 0;
bool g_clip_last_ok = false;
std::string g_clip_snap_filter = "all";
size_t g_clip_snap_total = 0;
std::vector<std::string> g_clip_snap_labels;
AiDetector::ClipState g_clip_snap_state;
unsigned g_clip_rev = 0;
char g_ai_model_name[32] = "yolo11n";
char g_ai_model_path[128] = ""; /* resolved from the platform model registry at startup */
char g_ai_mode[16] = "stream";
float g_ai_conf = 0.40f;
float g_ai_nms = 0.45f;
int g_ai_interval_ms = 40;
struct sockaddr_in g_ai_sub_addr;
bool g_ai_sub_enabled = false;
double g_ai_last_infer_ms = 0.0;
double g_ai_last_fps = 0.0;
double g_stream_last_fps = 0.0;
double g_stream_last_kbps = 0.0;
int g_out_w = 1280;
int g_out_h = 720;
int g_bitrate_kbps = 1500;
int g_gop = 15;
char g_isp_preset[16] = "normal";
