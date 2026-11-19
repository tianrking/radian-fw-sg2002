/* OpenDive camera firmware entry point.
 * Chip-independent: everything that touches the SoC goes through hal/ (see platforms/<chip>/). */
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "common/runtime.h"
#include "core/ai_service/ai_worker.h"
#include "core/app_state.h"
#include "core/control/udp_ctrl.h"
#include "core/stream/stream_hub.h"
#include "hal/npu.h"
#include "hal/video.h"

static void on_signal(int sig) {
    (void)sig;
    g_running = 0;
}

int main(int argc, char *argv[]) {
    int out_w = 1280;
    int out_h = 720;
    int http_port = 8554;
    int bitrate_kbps = 2000;

    if (argc >= 3) {
        out_w = atoi(argv[1]);
        out_h = atoi(argv[2]);
    }
    if (argc >= 4) http_port = atoi(argv[3]);
    if (argc >= 5) bitrate_kbps = atoi(argv[4]);
    g_out_w = out_w;
    g_out_h = out_h;
    g_bitrate_kbps = bitrate_kbps;
    g_udp_fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (g_udp_fd >= 0) {
        int sndbuf = 512 * 1024;
        setsockopt(g_udp_fd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
        int tos = 0xA0; /* WMM AC_VI video priority */
        setsockopt(g_udp_fd, IPPROTO_IP, IP_TOS, &tos, sizeof(tos));
    }
    if (argc >= 6 && argv[5][0] != '\0' && g_udp_fd >= 0) {
        int udp_port = (argc >= 7) ? atoi(argv[6]) : 8555;
        memset(&g_udp_addr, 0, sizeof(g_udp_addr));
        g_udp_addr.sin_family = AF_INET;
        g_udp_addr.sin_port = htons((uint16_t)udp_port);
        if (inet_pton(AF_INET, argv[5], &g_udp_addr.sin_addr) == 1) {
            g_udp_enabled = true;
            g_udp_dynamic = false;
            printf("[lichee_cam_c] UDP-TS target: %s:%d (VLC: udp://@:%d)\n", argv[5], udp_port, udp_port);
        }
    }

    int ctrl_port = (argc >= 8) ? atoi(argv[7]) : 8556;
    g_ctrl_fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (g_ctrl_fd >= 0) {
        int optc = 1;
        setsockopt(g_ctrl_fd, SOL_SOCKET, SO_REUSEADDR, &optc, sizeof(optc));
        struct timeval ctv = {0, 200000};
        setsockopt(g_ctrl_fd, SOL_SOCKET, SO_RCVTIMEO, &ctv, sizeof(ctv));
        struct sockaddr_in caddr;
        memset(&caddr, 0, sizeof(caddr));
        caddr.sin_family = AF_INET;
        caddr.sin_addr.s_addr = INADDR_ANY;
        caddr.sin_port = htons((uint16_t)ctrl_port);
        if (bind(g_ctrl_fd, (struct sockaddr *)&caddr, sizeof(caddr)) == 0) {
            printf("[lichee_cam_c] UDP Control listening on 0.0.0.0:%d (START/STOP/PING/IDR)\n", ctrl_port);
        } else {
            perror("ctrl bind");
            close(g_ctrl_fd);
            g_ctrl_fd = -1;
        }
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);

    printf("[lichee_cam_c] Starting %dx%d H.264 MPEG-TS HTTP server on 0.0.0.0:%d (%d kbps)\n",
           out_w, out_h, http_port, bitrate_kbps);
    fflush(stdout);

    int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)http_port);
    if (bind(listen_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(listen_fd, 8) != 0) {
        perror("bind/listen");
        return -1;
    }

    HalVideoConfig vcfg;
    vcfg.out_w = out_w;
    vcfg.out_h = out_h;
    vcfg.bitrate_kbps = bitrate_kbps;
    vcfg.gop = g_gop;
    if (!hal_video_init(&vcfg)) return -1;

    /* Default AI model file comes from the platform's model registry. */
    {
        const char *def_path = hal_npu_model_path(g_ai_model_name);
        snprintf(g_ai_model_path, sizeof(g_ai_model_path), "%s", def_path ? def_path : "");
    }

    uint64_t total_frames = 0, stat_frames = 0, stat_bytes = 0;
    uint64_t t_stat = 0;
    pthread_t srv_tid, ctrl_tid, ai_tid;
    bool srv_started = false;
    bool ctrl_started = false;
    bool ai_started = false;

    if (pthread_create(&srv_tid, NULL, http_accept_thread, &listen_fd) == 0) {
        srv_started = true;
    }
    if (g_ctrl_fd >= 0) {
        if (pthread_create(&ctrl_tid, NULL, udp_ctrl_thread, &g_ctrl_fd) == 0) {
            ctrl_started = true;
        }
    }
    if (pthread_create(&ai_tid, NULL, ai_worker_thread, NULL) == 0) {
        ai_started = true;
    }
    printf("[lichee_cam_c] HTTP-TS READY: http://192.168.88.1:%d/live.ts\n", http_port);
    fflush(stdout);

    t_stat = now_ms();
    uint64_t pts_base_90k = now_90k();
    uint64_t hw_pts_base_us = 0;

    while (g_running) {
        HalEncodedFrame ef;
        HalReadResult rr = hal_video_read_encoded(&ef);
        if (rr == HAL_READ_STOP) break;
        uint64_t hw_pts_us = ef.pts_us;
        if (hw_pts_base_us == 0 && hw_pts_us > 0) hw_pts_base_us = hw_pts_us;
        if (rr != HAL_READ_OK) continue;

        size_t total_len = ef.len;
        uint64_t pts_90k = (hw_pts_us >= hw_pts_base_us && hw_pts_base_us > 0)
            ? (((hw_pts_us - hw_pts_base_us) * 9ULL) / 100ULL)
            : (now_90k() - pts_base_90k);
        if (ef.data) broadcast_ts_frame(ef.data, total_len, pts_90k);

        hal_video_release_encoded();

        total_frames++;
        stat_frames++;
        stat_bytes += total_len;

        uint64_t now = now_ms();
        if (now - t_stat >= 2000) {
            int ncli = stream_http_client_count();
            double dt_s = (double)(now - t_stat) / 1000.0;
            g_stream_last_fps = (double)stat_frames / dt_s;
            g_stream_last_kbps = ((double)stat_bytes * 8.0) / (dt_s * 1000.0);
            printf("[STAT] fps=%.1f | bitrate=%.0f kbps | clients=%d | total_frames=%llu\n",
                   (double)stat_frames / dt_s, ((double)stat_bytes * 8.0) / (dt_s * 1000.0),
                   ncli, (unsigned long long)total_frames);
            fflush(stdout);
            stat_frames = 0;
            stat_bytes = 0;
            t_stat = now;
        }
    }

    g_running = 0;
    shutdown(listen_fd, SHUT_RDWR);
    close(listen_fd);
    if (srv_started) pthread_join(srv_tid, NULL);
    if (ctrl_started) pthread_join(ctrl_tid, NULL);
    if (ai_started) pthread_join(ai_tid, NULL);
    if (g_ctrl_fd >= 0) close(g_ctrl_fd);
    if (g_udp_fd >= 0) close(g_udp_fd);
    hal_video_deinit();
    return 0;
}
