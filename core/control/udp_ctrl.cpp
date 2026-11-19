#include "core/control/udp_ctrl.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>
#include <string>
#include <vector>

#include "common/base64.h"
#include "common/paths.h"
#include "common/runtime.h"
#include "core/ai/ai_detector.hpp"
#include "core/ai_service/highlights.h"
#include "core/app_state.h"
#include "core/camera/isp_ctrl.h"
#include "hal/npu.h"
#include "hal/video.h"

/* Queue a CLIP request for ai_worker_thread. Returns its sequence number, 0 if the queue is full. */
static unsigned clip_post(ClipRequest &req) {
    pthread_mutex_lock(&g_ai_mtx);
    unsigned seq = 0;
    if (g_clip_queue.size() < (size_t)CLIP_QUEUE_MAX) {
        seq = ++g_clip_req_seq;
        if (seq == 0) seq = ++g_clip_req_seq; /* 0 means "not queued" */
        req.seq = seq;
        g_clip_queue.push_back(req);
    }
    pthread_mutex_unlock(&g_ai_mtx);
    return seq;
}

/* Wait (<= 2 s) until the request with this sequence number has been applied. */
static bool clip_wait(unsigned seq) {
    if (seq == 0) return false;
    for (int i = 0; i < 80; i++) {
        pthread_mutex_lock(&g_ai_mtx);
        bool done = (int)(g_clip_done_seq - seq) >= 0;
        pthread_mutex_unlock(&g_ai_mtx);
        if (done) return true;
        usleep(25000);
    }
    return false;
}

static bool clip_post_and_wait(ClipRequest::Type type, const char *text) {
    ClipRequest req;
    req.type = type;
    if (text) req.text = text;
    return clip_wait(clip_post(req));
}

/* Requests whose effect the client confirms later with CLIP INFO are only queued. */
static bool clip_post_value(ClipRequest::Type type, uint32_t id, float value) {
    ClipRequest req;
    req.type = type;
    req.id = id;
    req.value = value;
    return clip_post(req) != 0;
}

/* "CLIP SET <id> <base64 label> <scale> <base64 int8[dim]>": one text embedding, quantised
 * as embed[i] = int8[i] * scale. Returns NULL on success, else the error word. */
static const char *clip_parse_set(const char *args, int dim, ClipRequest &req) {
    unsigned long id = 0;
    char lab64[200];
    float scale = 0.0f;
    int pos = 0;
    if (sscanf(args, "%lu %199s %f %n", &id, lab64, &scale, &pos) != 3 || pos <= 0) return "CLIP_ARG";
    if (id == 0 || id > 0x7FFFFFFFul || !(scale > 0.0f) || !(scale < 1.0f)) return "CLIP_ARG";

    std::string label, raw;
    if (!base64_decode(lab64, strlen(lab64), label) || label.empty()) return "CLIP_ARG";
    const char *e64 = args + pos;
    if (!base64_decode(e64, strlen(e64), raw)) return "CLIP_ARG";
    if (dim <= 0 || raw.size() != (size_t)dim) return "CLIP_DIM";

    req.type = ClipRequest::USER_SET;
    req.id = (uint32_t)id;
    req.text = label;
    req.embed.resize((size_t)dim);
    bool nonzero = false;
    for (int i = 0; i < dim; i++) {
        int8_t q = (int8_t)raw[(size_t)i];
        if (q != 0) nonzero = true;
        req.embed[(size_t)i] = (float)q * scale;
    }
    return nonzero ? NULL : "CLIP_ARG";
}

static std::string device_capabilities() {
    char prefix[384];
    snprintf(prefix, sizeof(prefix),
             "{\"protocol\":{\"major\":1,\"minor\":1},"
             "\"device\":{\"board\":\"licheerv-nano\",\"soc\":\"sg2002\",\"sensor\":\"gc4653\"},"
             "\"preview\":{\"width\":%d,\"height\":%d,\"fps\":30,\"codec\":\"h264\","
             "\"transports\":[\"udp-ts\",\"http-ts\"]},\"ai\":{\"models\":[",
             g_out_w, g_out_h);
    std::string result(prefix);
    bool first = true;
    bool clip_installed = false;
    for (int i = 0; i < hal_npu_model_count(); ++i) {
        const char *task = hal_npu_installed_model_task(i);
        if (!task) continue;
        const char *id = hal_npu_model_name(i);
        if (strcmp(id, "clip") == 0) {
            if (access(CLIP_PROMPTS_PATH, R_OK) != 0) continue;
            clip_installed = true;
        }
        if (!first) result += ',';
        result += "{\"id\":\"" + AiDetector::escape_json(id) + "\",\"task\":\"" +
                  AiDetector::escape_json(task) + "\"}";
        first = false;
    }
    result += ']';
    if (clip_installed) {
        result += ",\"clip_user\":{\"model_id\":\"clip\",\"embedding_space\":\"mobileclip2-s0-dfndr2b-v1\","
                  "\"dimensions\":512}";
    }
    result += "}}\n";
    return result;
}

void *udp_ctrl_thread(void *arg) {
    int cfd = *(int *)arg;
    char buf[2048]; /* CLIP SET carries a ~700 character embedding */
    while (g_running) {
        struct sockaddr_in cli;
        socklen_t clen = sizeof(cli);
        ssize_t n = recvfrom(cfd, buf, sizeof(buf) - 1, 0, (struct sockaddr *)&cli, &clen);
        if (n <= 0) {
            if (!g_running) break;
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                usleep(20000);
                continue;
            }
            break;
        }
        buf[n] = '\0';
        while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) {
            buf[--n] = '\0';
        }

        char resp[512];
        if (strcmp(buf, "GET_CAPS") == 0) {
            const std::string caps = device_capabilities();
            sendto(cfd, caps.data(), caps.size(), 0, (struct sockaddr *)&cli, clen);
            continue;
        } else if (strncmp(buf, "START", 5) == 0) {
            int port = 8555;
            if (sscanf(buf + 5, "%d", &port) != 1 || port <= 0 || port > 65535) port = 8555;
            pthread_mutex_lock(&g_udp_mtx);
            memset(&g_udp_addr, 0, sizeof(g_udp_addr));
            g_udp_addr.sin_family = AF_INET;
            g_udp_addr.sin_addr = cli.sin_addr;
            g_udp_addr.sin_port = htons((uint16_t)port);
            g_udp_enabled = true;
            g_udp_dynamic = true;
            g_udp_wait_idr = true;
            g_udp_last_hb_ms = now_ms();
            pthread_mutex_unlock(&g_udp_mtx);

            pthread_mutex_lock(&g_ai_mtx);
            if (!g_ai_sub_enabled) {
                memset(&g_ai_sub_addr, 0, sizeof(g_ai_sub_addr));
                g_ai_sub_addr.sin_family = AF_INET;
                g_ai_sub_addr.sin_addr = cli.sin_addr;
                g_ai_sub_addr.sin_port = htons(8557);
                g_ai_sub_enabled = true;
            }
            pthread_mutex_unlock(&g_ai_mtx);

            hal_video_request_idr();
            snprintf(resp, sizeof(resp), "OK STARTED %s:%d\n", inet_ntoa(cli.sin_addr), port);
            printf("[CTRL] %s", resp);
            fflush(stdout);
        } else if (strncmp(buf, "PING", 4) == 0) {
            pthread_mutex_lock(&g_udp_mtx);
            bool active = g_udp_enabled;
            if (active && g_udp_dynamic) {
                g_udp_last_hb_ms = now_ms();
            }
            pthread_mutex_unlock(&g_udp_mtx);
            snprintf(resp, sizeof(resp), "OK PONG %d\n", active ? 1 : 0);
        } else if (strcmp(buf, "STOP") == 0) {
            pthread_mutex_lock(&g_udp_mtx);
            g_udp_enabled = false;
            g_udp_dynamic = false;
            pthread_mutex_unlock(&g_udp_mtx);
            pthread_mutex_lock(&g_ai_mtx);
            g_ai_sub_enabled = false;
            pthread_mutex_unlock(&g_ai_mtx);
            snprintf(resp, sizeof(resp), "OK STOPPED\n");
            printf("[CTRL] STOP from %s\n", inet_ntoa(cli.sin_addr));
            fflush(stdout);
        } else if (strcmp(buf, "IDR") == 0) {
            hal_video_request_idr();
            snprintf(resp, sizeof(resp), "OK IDR\n");
        } else if (strncmp(buf, "BITRATE", 7) == 0) {
            int kbps = 1200;
            if (sscanf(buf + 7, "%d", &kbps) == 1 && kbps >= 200 && kbps <= 10000) {
                int hrc = hal_video_set_bitrate(kbps);
                if (hrc != HAL_ERR_GET) {
                    if (hrc == HAL_OK) {
                        pthread_mutex_lock(&g_ai_mtx);
                        g_bitrate_kbps = kbps;
                        pthread_mutex_unlock(&g_ai_mtx);
                        snprintf(resp, sizeof(resp), "OK BITRATE %d\n", kbps);
                        printf("[CTRL] Bitrate -> %d kbps\n", kbps);
                        fflush(stdout);
                    } else {
                        snprintf(resp, sizeof(resp), "ERR SET_ATTR\n");
                    }
                } else {
                    snprintf(resp, sizeof(resp), "ERR GET_ATTR\n");
                }
            } else {
                snprintf(resp, sizeof(resp), "ERR RANGE\n");
            }
        } else if (strncmp(buf, "GOP", 3) == 0) {
            int gop = 15;
            if (sscanf(buf + 3, "%d", &gop) == 1 && gop >= 5 && gop <= 120) {
                int hrc = hal_video_set_gop(gop);
                if (hrc != HAL_ERR_GET) {
                    if (hrc == HAL_OK) {
                        pthread_mutex_lock(&g_ai_mtx);
                        g_gop = gop;
                        pthread_mutex_unlock(&g_ai_mtx);
                        snprintf(resp, sizeof(resp), "OK GOP %d\n", gop);
                    } else {
                        snprintf(resp, sizeof(resp), "ERR SET_ATTR\n");
                    }
                } else {
                    snprintf(resp, sizeof(resp), "ERR GET_ATTR\n");
                }
            } else {
                snprintf(resp, sizeof(resp), "ERR RANGE\n");
            }
        } else if (strncmp(buf, "AI ", 3) == 0) {
            const char *arg = buf + 3;
            if (strncmp(arg, "ON", 2) == 0) {
                pthread_mutex_lock(&g_ai_mtx);
                g_ai_enabled = true;
                snprintf(g_ai_mode, sizeof(g_ai_mode), "ai");
                if (!g_ai_sub_enabled) {
                    memset(&g_ai_sub_addr, 0, sizeof(g_ai_sub_addr));
                    g_ai_sub_addr.sin_family = AF_INET;
                    g_ai_sub_addr.sin_addr = cli.sin_addr;
                    g_ai_sub_addr.sin_port = htons(8557);
                    g_ai_sub_enabled = true;
                }
                pthread_mutex_unlock(&g_ai_mtx);
                snprintf(resp, sizeof(resp), "OK AI ON model=%s\n", g_ai_model_name);
                printf("[CTRL] Edge AI -> ON (%s)\n", g_ai_model_name);
                fflush(stdout);
            } else if (strncmp(arg, "OFF", 3) == 0) {
                pthread_mutex_lock(&g_ai_mtx);
                g_ai_enabled = false;
                snprintf(g_ai_mode, sizeof(g_ai_mode), "stream");
                pthread_mutex_unlock(&g_ai_mtx);
                snprintf(resp, sizeof(resp), "OK AI OFF\n");
                printf("[CTRL] Edge AI -> OFF\n");
                fflush(stdout);
            } else if (strncmp(arg, "MODEL ", 6) == 0) {
                char mname[32] = {0};
                if (sscanf(arg + 6, "%31s", mname) == 1) {
                    const char *mpath = hal_npu_model_path(mname);
                    if (!mpath) {
                        snprintf(resp, sizeof(resp), "ERR UNKNOWN_MODEL\n");
                    } else {
                        pthread_mutex_lock(&g_ai_mtx);
                        snprintf(g_ai_model_name, sizeof(g_ai_model_name), "%s", mname);
                        snprintf(g_ai_model_path, sizeof(g_ai_model_path), "%s", mpath);
                        g_ai_reload = true;
                        pthread_mutex_unlock(&g_ai_mtx);
                        snprintf(resp, sizeof(resp), "OK AI MODEL %s\n", mname);
                    }
                } else {
                    snprintf(resp, sizeof(resp), "ERR MODEL_ARG\n");
                }
            } else if (strncmp(arg, "THRESH ", 7) == 0) {
                float c = 0.40f, nms_v = 0.45f;
                int parsed = sscanf(arg + 7, "%f %f", &c, &nms_v);
                if (parsed >= 1 && c >= 0.05f && c <= 0.95f) {
                    pthread_mutex_lock(&g_ai_mtx);
                    g_ai_conf = c;
                    if (parsed >= 2 && nms_v >= 0.10f && nms_v <= 0.95f) g_ai_nms = nms_v;
                    pthread_mutex_unlock(&g_ai_mtx);
                    snprintf(resp, sizeof(resp), "OK AI THRESH %.2f %.2f\n", g_ai_conf, g_ai_nms);
                } else {
                    snprintf(resp, sizeof(resp), "ERR THRESH_RANGE\n");
                }
            } else if (strncmp(arg, "INTERVAL ", 9) == 0) {
                int ms = 40;
                if (sscanf(arg + 9, "%d", &ms) == 1 && ms >= 0 && ms <= 5000) {
                    pthread_mutex_lock(&g_ai_mtx);
                    g_ai_interval_ms = ms;
                    pthread_mutex_unlock(&g_ai_mtx);
                    snprintf(resp, sizeof(resp), "OK AI INTERVAL %d\n", ms);
                } else {
                    snprintf(resp, sizeof(resp), "ERR INTERVAL_RANGE\n");
                }
            } else if (strncmp(arg, "SUB", 3) == 0) {
                int port = 8557;
                if (sscanf(arg + 3, "%d", &port) != 1 || port <= 0 || port > 65535) port = 8557;
                pthread_mutex_lock(&g_ai_mtx);
                memset(&g_ai_sub_addr, 0, sizeof(g_ai_sub_addr));
                g_ai_sub_addr.sin_family = AF_INET;
                g_ai_sub_addr.sin_addr = cli.sin_addr;
                g_ai_sub_addr.sin_port = htons((uint16_t)port);
                g_ai_sub_enabled = true;
                pthread_mutex_unlock(&g_ai_mtx);
                snprintf(resp, sizeof(resp), "OK AI SUB %s:%d\n", inet_ntoa(cli.sin_addr), port);
            } else if (strncmp(arg, "UNSUB", 5) == 0) {
                pthread_mutex_lock(&g_ai_mtx);
                g_ai_sub_enabled = false;
                pthread_mutex_unlock(&g_ai_mtx);
                snprintf(resp, sizeof(resp), "OK AI UNSUB\n");
            } else if (strncmp(arg, "LIST", 4) == 0) {
                /* The model list is whatever the platform's registry offers (hal/npu.h). */
                std::string names;
                for (int mi = 0; mi < hal_npu_model_count(); mi++) {
                    if (mi) names += ",";
                    names += "\"";
                    names += hal_npu_model_name(mi);
                    names += "\"";
                }
                pthread_mutex_lock(&g_ai_mtx);
                snprintf(resp, sizeof(resp),
                         "{\"models\":[%s],\"current\":\"%s\"}\n",
                         names.c_str(), g_ai_model_name);
                pthread_mutex_unlock(&g_ai_mtx);
            } else {
                snprintf(resp, sizeof(resp), "ERR AI_CMD\n");
            }
        } else if (strncmp(buf, "CLIP ", 5) == 0) {
            const char *carg = buf + 5;
            if (strcmp(carg, "RELOAD") == 0) {
                if (clip_post_and_wait(ClipRequest::RELOAD, NULL)) {
                    pthread_mutex_lock(&g_ai_mtx);
                    bool rok = g_clip_last_ok;
                    size_t total = g_clip_snap_total;
                    pthread_mutex_unlock(&g_ai_mtx);
                    if (rok) snprintf(resp, sizeof(resp), "OK CLIP RELOAD count=%zu\n", total);
                    else snprintf(resp, sizeof(resp), "ERR CLIP_RELOAD\n");
                } else {
                    snprintf(resp, sizeof(resp), "ERR CLIP_BUSY\n");
                }
            } else if (strcmp(carg, "LIST") == 0) {
                std::string f;
                size_t total;
                std::vector<std::string> labels;
                pthread_mutex_lock(&g_ai_mtx);
                f = g_clip_snap_filter;
                total = g_clip_snap_total;
                labels = g_clip_snap_labels;
                pthread_mutex_unlock(&g_ai_mtx);
                char hb[96];
                snprintf(hb, sizeof(hb), "{\"count\":%zu,\"total\":%zu,\"filter\":\"", labels.size(), total);
                std::string js = hb;
                js += AiDetector::escape_json(f);
                js += "\",\"prompts\":[";
                for (size_t i = 0; i < labels.size(); i++) {
                    if (i) js += ",";
                    js += "\"" + AiDetector::escape_json(labels[i]) + "\"";
                }
                js += "]}\n";
                sendto(cfd, js.data(), js.size(), 0, (struct sockaddr *)&cli, clen);
                continue;
            } else if (strncmp(carg, "FILTER", 6) == 0 && (carg[6] == '\0' || carg[6] == ' ')) {
                const char *farg = carg + 6;
                while (*farg == ' ') farg++;
                char fcopy[64];
                snprintf(fcopy, sizeof(fcopy), "%s", *farg ? farg : "all");
                if (clip_post_and_wait(ClipRequest::FILTER, fcopy)) {
                    snprintf(resp, sizeof(resp), "OK CLIP FILTER %s\n", fcopy);
                } else {
                    snprintf(resp, sizeof(resp), "ERR CLIP_BUSY\n");
                }
            } else if (strncmp(carg, "SET ", 4) == 0) {
                pthread_mutex_lock(&g_ai_mtx);
                int dim = g_clip_snap_state.dim;
                pthread_mutex_unlock(&g_ai_mtx);
                ClipRequest req;
                const char *err = clip_parse_set(carg + 4, dim, req);
                if (err) {
                    snprintf(resp, sizeof(resp), "ERR %s\n", err);
                } else if (!clip_wait(clip_post(req))) {
                    snprintf(resp, sizeof(resp), "ERR CLIP_BUSY\n");
                } else {
                    pthread_mutex_lock(&g_ai_mtx);
                    bool applied = g_clip_last_ok;
                    pthread_mutex_unlock(&g_ai_mtx);
                    if (applied) snprintf(resp, sizeof(resp), "OK CLIP SET %u\n", (unsigned)req.id);
                    else snprintf(resp, sizeof(resp), "ERR CLIP_SET\n");
                }
            } else if (strncmp(carg, "DEL ", 4) == 0) {
                unsigned long id = 0;
                if (sscanf(carg + 4, "%lu", &id) != 1 || id == 0 || id > 0x7FFFFFFFul) {
                    snprintf(resp, sizeof(resp), "ERR CLIP_ARG\n");
                } else if (!clip_post_value(ClipRequest::USER_DEL, (uint32_t)id, 0.0f)) {
                    snprintf(resp, sizeof(resp), "ERR CLIP_BUSY\n");
                } else {
                    snprintf(resp, sizeof(resp), "OK CLIP DEL %lu\n", id);
                }
            } else if (strcmp(carg, "CLEAR") == 0) {
                if (clip_post_value(ClipRequest::USER_CLEAR, 0, 0.0f)) snprintf(resp, sizeof(resp), "OK CLIP CLEAR\n");
                else snprintf(resp, sizeof(resp), "ERR CLIP_BUSY\n");
            } else if (strcmp(carg, "SRC user") == 0 || strcmp(carg, "SRC bank") == 0) {
                bool user = (carg[4] == 'u');
                if (clip_post_value(ClipRequest::SOURCE, 0, user ? 1.0f : 0.0f)) {
                    snprintf(resp, sizeof(resp), "OK CLIP SRC %s\n", user ? "user" : "bank");
                } else {
                    snprintf(resp, sizeof(resp), "ERR CLIP_BUSY\n");
                }
            } else if (strncmp(carg, "THRESH ", 7) == 0) {
                float t = 0.0f;
                if (sscanf(carg + 7, "%f", &t) != 1 || !(t >= 0.05f && t <= 0.50f)) {
                    snprintf(resp, sizeof(resp), "ERR CLIP_RANGE\n");
                } else if (!clip_post_value(ClipRequest::THRESH, 0, t)) {
                    snprintf(resp, sizeof(resp), "ERR CLIP_BUSY\n");
                } else {
                    snprintf(resp, sizeof(resp), "OK CLIP THRESH %.3f\n", t);
                }
            } else if (strcmp(carg, "MAP 0") == 0 || strcmp(carg, "MAP 1") == 0) {
                bool on = (carg[4] == '1');
                if (clip_post_value(ClipRequest::MAP, 0, on ? 1.0f : 0.0f)) {
                    snprintf(resp, sizeof(resp), "OK CLIP MAP %d\n", on ? 1 : 0);
                } else {
                    snprintf(resp, sizeof(resp), "ERR CLIP_BUSY\n");
                }
            } else if (strcmp(carg, "INFO") == 0) {
                /* Waits for everything queued so far, so the answer reflects earlier commands. */
                if (!clip_post_and_wait(ClipRequest::SYNC, NULL)) {
                    snprintf(resp, sizeof(resp), "ERR CLIP_BUSY\n");
                } else {
                    pthread_mutex_lock(&g_ai_mtx);
                    AiDetector::ClipState st = g_clip_snap_state;
                    std::string filter = g_clip_snap_filter;
                    unsigned rev = g_clip_rev;
                    pthread_mutex_unlock(&g_ai_mtx);
                    char hb[256];
                    snprintf(hb, sizeof(hb),
                             "{\"src\":\"%s\",\"thresh\":%.3f,\"map\":%d,\"grid\":[%d,%d],\"dim\":%d,"
                             "\"bank\":%zu,\"bank_active\":%zu,\"max_user\":%d,\"rev\":%u,\"filter\":\"",
                             st.user ? "user" : "bank", st.thresh, st.map ? 1 : 0, st.grid_w, st.grid_h, st.dim,
                             st.n_bank, st.n_bank_active, AiDetector::kClipMaxUser, rev);
                    std::string js = hb;
                    js += AiDetector::escape_json(filter);
                    js += "\",\"ids\":[";
                    for (size_t i = 0; i < st.user_ids.size(); i++) {
                        snprintf(hb, sizeof(hb), "%s%u", i ? "," : "", (unsigned)st.user_ids[i]);
                        js += hb;
                    }
                    js += "]}\n";
                    sendto(cfd, js.data(), js.size(), 0, (struct sockaddr *)&cli, clen);
                    continue;
                }
            } else {
                snprintf(resp, sizeof(resp), "ERR CLIP_CMD\n");
            }
        } else if (strncmp(buf, "MODE ", 5) == 0) {
            char mode[16] = {0};
            if (sscanf(buf + 5, "%15s", mode) == 1) {
                pthread_mutex_lock(&g_ai_mtx);
                if (strcmp(mode, "stream") == 0) {
                    g_ai_enabled = false;
                    snprintf(g_ai_mode, sizeof(g_ai_mode), "stream");
                } else if (strcmp(mode, "ai") == 0) {
                    g_ai_enabled = true;
                    g_ai_interval_ms = 33;
                    snprintf(g_ai_mode, sizeof(g_ai_mode), "ai");
                } else if (strcmp(mode, "eco") == 0) {
                    g_ai_enabled = true;
                    g_ai_interval_ms = 200;
                    snprintf(g_ai_mode, sizeof(g_ai_mode), "eco");
                }
                pthread_mutex_unlock(&g_ai_mtx);
                snprintf(resp, sizeof(resp), "OK MODE %s\n", g_ai_mode);
            } else {
                snprintf(resp, sizeof(resp), "ERR MODE_ARG\n");
            }
        } else if (strncmp(buf, "PRESET ", 7) == 0) {
            char p[16] = "WIDE";
            sscanf(buf + 7, "%15s", p);
            pthread_mutex_lock(&g_udp_mtx);
            snprintf(g_cam_preset, sizeof(g_cam_preset), "%s", p);
            pthread_mutex_unlock(&g_udp_mtx);
            snprintf(resp, sizeof(resp), "OK PRESET %s\n", p);
            printf("[CTRL] Preset -> %s\n", p);
            fflush(stdout);
        } else if (strncmp(buf, "ISP PRESET ", 11) == 0) {
            char preset[16] = {0};
            if (sscanf(buf + 11, "%15s", preset) == 1) {
                apply_isp_preset(preset);
                snprintf(resp, sizeof(resp), "OK ISP PRESET %s\n", g_isp_preset);
            } else {
                snprintf(resp, sizeof(resp), "ERR ISP_ARG\n");
            }
        } else if (strncmp(buf, "ISP ", 4) == 0) {
            int wb = 0, ev = 0, sh = 16667, iso = 1600;
            if (sscanf(buf + 4, "%d %d %d %d", &wb, &ev, &sh, &iso) == 4) {
                apply_isp_exposure(wb, ev, sh, iso);
                snprintf(resp, sizeof(resp), "OK ISP %d %d %d %d\n", wb, ev, sh, iso);
                printf("[CTRL] ISP wb=%dK ev=%.1f sh=%dus iso=%d\n", wb, ev / 10.0, sh, iso);
                fflush(stdout);
            } else {
                snprintf(resp, sizeof(resp), "ERR ISP_ARGS\n");
            }
        } else if (strncmp(buf, "ENHANCE ", 8) == 0) {
            int a = 0, d = 0, n = 0, e = 0, h = 0;
            if (sscanf(buf + 8, "%d %d %d %d %d", &a, &d, &n, &e, &h) == 5) {
                pthread_mutex_lock(&g_udp_mtx);
                g_enh_aqua = a; g_enh_dehaze = d; g_enh_dnr = n; g_enh_eis = e; g_enh_horizon = h;
                pthread_mutex_unlock(&g_udp_mtx);
                apply_isp_pipeline();
                pthread_mutex_lock(&g_ai_mtx);
                snprintf(g_isp_preset, sizeof(g_isp_preset), "%s",
                         a ? "aqua" : (d ? "dehaze" : (n ? "night" : "normal")));
                pthread_mutex_unlock(&g_ai_mtx);
                snprintf(resp, sizeof(resp), "OK ENHANCE %d %d %d %d %d\n", a, d, n, e, h);
                printf("[CTRL] Enhance aqua=%d dehaze=%d dnr=%d eis=%d horizon=%d\n", a, d, n, e, h);
                fflush(stdout);
            } else {
                snprintf(resp, sizeof(resp), "ERR ENHANCE_ARGS\n");
            }
        } else if (strcmp(buf, "TELEM") == 0) {
            /* Placeholder telemetry until MS5837 I2C depth/temp sensor is wired */
            snprintf(resp, sizeof(resp), "OK depth=0.0 temp=26.5 max_depth=0.0 dive_sec=0 vz=0.0\n");
        } else if (strcmp(buf, "HIGHLIGHTS") == 0) {
            std::string hl = "{\"count\":";
            pthread_mutex_lock(&g_ai_mtx);
            char hbuf[256];
            snprintf(hbuf, sizeof(hbuf), "%d,\"items\":[", g_hl_count);
            hl += hbuf;
            for (int i = 0; i < g_hl_count; i++) {
                std::string esc = AiDetector::escape_json(g_highlights[i].label);
                snprintf(hbuf, sizeof(hbuf), "%s{\"ts\":%llu,\"label\":\"%s\",\"score\":%.2f}",
                         i > 0 ? "," : "", (unsigned long long)g_highlights[i].ts_ms,
                         esc.c_str(), g_highlights[i].score);
                hl += hbuf;
            }
            pthread_mutex_unlock(&g_ai_mtx);
            hl += "]}\n";
            sendto(cfd, hl.data(), hl.size(), 0, (struct sockaddr *)&cli, clen);
            continue;
        } else if (strcmp(buf, "HIGHLIGHT_CLEAR") == 0) {
            pthread_mutex_lock(&g_ai_mtx);
            g_hl_count = 0;
            pthread_mutex_unlock(&g_ai_mtx);
            remove(OD_HIGHLIGHTS_PATH);
            snprintf(resp, sizeof(resp), "OK HIGHLIGHTS CLEARED\n");
        } else if (strcmp(buf, "STATUS") == 0 || strcmp(buf, "GET_CONFIG") == 0) {
            pthread_mutex_lock(&g_udp_mtx);
            int en = g_udp_enabled ? 1 : 0;
            pthread_mutex_unlock(&g_udp_mtx);
            pthread_mutex_lock(&g_ai_mtx);
            int ai = g_ai_enabled ? 1 : 0;
            int br = g_bitrate_kbps;
            int gop = g_gop;
            snprintf(resp, sizeof(resp),
                     "{\"streaming\":%d,\"fps\":%.1f,\"bitrate\":%d,\"gop\":%d,\"ai_enabled\":%d,"
                     "\"model\":\"%s\",\"conf\":%.2f,\"nms\":%.2f,\"infer_ms\":%.1f,"
                     "\"ai_fps\":%.1f,\"mode\":\"%s\",\"isp_preset\":\"%s\",\"highlights\":%d}\n",
                     en, g_stream_last_fps, br, gop, ai,
                     g_ai_model_name, g_ai_conf, g_ai_nms, g_ai_last_infer_ms,
                     g_ai_last_fps, g_ai_mode, g_isp_preset, g_hl_count);
            pthread_mutex_unlock(&g_ai_mtx);
        } else {
            snprintf(resp, sizeof(resp), "ERR UNKNOWN\n");
        }
        sendto(cfd, resp, strlen(resp), 0, (struct sockaddr *)&cli, clen);
    }
    return NULL;
}
