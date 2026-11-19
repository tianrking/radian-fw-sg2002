#include "core/stream/stream_hub.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "common/runtime.h"
#include "core/app_state.h"
#include "core/stream/ts_mux.h"
#include "hal/video.h"

/* ---------------- Multi-client HTTP Server ---------------- */
#define MAX_CLIENTS 4
#define CLI_RING_SIZE (1536 * 1024)

struct Client {
    int fd;
    bool active;
    bool wait_idr;
    pthread_mutex_t mtx;
    pthread_cond_t cond;
    uint8_t *ring;
    size_t head;
    size_t tail;
    size_t used;
};

static Client g_clients[MAX_CLIENTS];
static pthread_mutex_t g_cli_mtx = PTHREAD_MUTEX_INITIALIZER;

static void *client_send_thread(void *arg) {
    int slot = *(int *)arg;
    free(arg);
    Client *c = &g_clients[slot];
    uint8_t tmp[32768];

    while (g_running) {
        pthread_mutex_lock(&c->mtx);
        while (c->active && c->used == 0 && g_running) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_sec += 1;
            pthread_cond_timedwait(&c->cond, &c->mtx, &ts);
        }
        if (!c->active || !g_running) {
            pthread_mutex_unlock(&c->mtx);
            break;
        }
        size_t chunk = c->used < sizeof(tmp) ? c->used : sizeof(tmp);
        size_t first = CLI_RING_SIZE - c->head;
        if (first > chunk) first = chunk;
        memcpy(tmp, c->ring + c->head, first);
        if (chunk > first) {
            memcpy(tmp + first, c->ring, chunk - first);
        }
        c->head = (c->head + chunk) % CLI_RING_SIZE;
        c->used -= chunk;
        int fd = c->fd;
        pthread_mutex_unlock(&c->mtx);

        size_t off = 0;
        bool err = false;
        while (off < chunk && g_running) {
            ssize_t n = send(fd, tmp + off, chunk - off, MSG_NOSIGNAL);
            if (n > 0) {
                off += (size_t)n;
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                err = true;
                break;
            }
        }
        if (err) break;
    }

    pthread_mutex_lock(&g_cli_mtx);
    pthread_mutex_lock(&c->mtx);
    if (c->fd >= 0) {
        close(c->fd);
        c->fd = -1;
    }
    c->active = false;
    c->used = 0;
    c->head = 0;
    c->tail = 0;
    free(c->ring);
    c->ring = NULL;
    pthread_mutex_unlock(&c->mtx);
    pthread_mutex_unlock(&g_cli_mtx);

    printf("[HTTP] Client disconnected (slot %d)\n", slot);
    fflush(stdout);
    return NULL;
}

void broadcast_ts_frame(const uint8_t *nal_data, size_t nal_len, uint64_t pts_90k) {
    bool key = is_h264_idr(nal_data, nal_len);
    size_t ts_off = 0;
    uint8_t *ts_buf = ts_mux_frame(nal_data, nal_len, pts_90k, key, &ts_off);
    if (!ts_buf) return;

    pthread_mutex_lock(&g_cli_mtx);
    for (int i = 0; i < MAX_CLIENTS; i++) {
        Client *c = &g_clients[i];
        if (!c->active) continue;
        if (c->wait_idr) {
            if (!key) continue;
            c->wait_idr = false;
        }
        pthread_mutex_lock(&c->mtx);
        if (c->active && c->ring) {
            if (CLI_RING_SIZE - c->used >= ts_off) {
                size_t first_cp = CLI_RING_SIZE - c->tail;
                if (first_cp > ts_off) first_cp = ts_off;
                memcpy(c->ring + c->tail, ts_buf, first_cp);
                if (ts_off > first_cp) {
                    memcpy(c->ring, ts_buf + first_cp, ts_off - first_cp);
                }
                c->tail = (c->tail + ts_off) % CLI_RING_SIZE;
                c->used += ts_off;
                pthread_cond_signal(&c->cond);
            } else {
                /* Client too slow: drop queued frames and wait for next IDR */
                c->wait_idr = true;
            }
        }
        pthread_mutex_unlock(&c->mtx);
    }
    pthread_mutex_unlock(&g_cli_mtx);

    bool do_udp = false;
    struct sockaddr_in udp_target;
    int udp_fd = -1;
    pthread_mutex_lock(&g_udp_mtx);
    if (g_udp_enabled && g_udp_fd >= 0) {
        if (g_udp_dynamic && (now_ms() - g_udp_last_hb_ms > 8000ULL)) {
            g_udp_enabled = false;
            g_udp_dynamic = false;
            printf("[UDP] Heartbeat timeout, stopped streaming\n");
            fflush(stdout);
        } else if (g_udp_wait_idr && !key) {
            /* Wait for the requested IDR keyframe so player starts cleanly */
        } else {
            g_udp_wait_idr = false;
            do_udp = true;
            udp_target = g_udp_addr;
            udp_fd = g_udp_fd;
        }
    }
    pthread_mutex_unlock(&g_udp_mtx);

    if (do_udp) {
        /* 7 * 188 = 1316 bytes per UDP packet (fits 1500 MTU with zero fragmentation) */
        size_t uoff = 0;
        size_t pkt_cnt = 0;
        while (uoff < ts_off) {
            size_t chunk = ts_off - uoff;
            if (chunk > 1316) chunk = 1316;
            sendto(udp_fd, ts_buf + uoff, chunk, MSG_DONTWAIT,
                   (struct sockaddr *)&udp_target, sizeof(udp_target));
            uoff += chunk;
            if ((++pkt_cnt % 6) == 0 && uoff < ts_off) usleep(120);
        }
    }

    free(ts_buf);
}

void *http_accept_thread(void *arg) {
    int listen_fd = *(int *)arg;
    while (g_running) {
        struct sockaddr_in cli_addr;
        socklen_t len = sizeof(cli_addr);
        int cfd = accept(listen_fd, (struct sockaddr *)&cli_addr, &len);
        if (cfd < 0) {
            if (!g_running) break;
            if (errno == EINTR || errno == EAGAIN) {
                usleep(20000);
                continue;
            }
            break;
        }

        char req[1024];
        struct timeval tv = {2, 0};
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ssize_t r = recv(cfd, req, sizeof(req) - 1, 0);
        if (r <= 0) {
            close(cfd);
            continue;
        }
        req[r] = '\0';

        int flag = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
        int sndbuf = 256 * 1024;
        setsockopt(cfd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
        struct timeval stv = {5, 0};
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));

        const char *hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: video/mp2t\r\n"
            "Cache-Control: no-cache, no-store\r\n"
            "Connection: close\r\n"
            "Access-Control-Allow-Origin: *\r\n\r\n";
        if (send(cfd, hdr, strlen(hdr), MSG_NOSIGNAL) <= 0) {
            close(cfd);
            continue;
        }

        pthread_mutex_lock(&g_cli_mtx);
        int slot = -1;
        for (int i = 0; i < MAX_CLIENTS; i++) {
            if (!g_clients[i].active) {
                uint8_t *ring = (uint8_t *)malloc(CLI_RING_SIZE);
                if (!ring) break;
                pthread_mutex_init(&g_clients[i].mtx, NULL);
                pthread_cond_init(&g_clients[i].cond, NULL);
                g_clients[i].fd = cfd;
                g_clients[i].ring = ring;
                g_clients[i].head = 0;
                g_clients[i].tail = 0;
                g_clients[i].used = 0;
                g_clients[i].wait_idr = true;
                g_clients[i].active = true;
                slot = i;
                break;
            }
        }
        pthread_mutex_unlock(&g_cli_mtx);

        if (slot < 0) {
            close(cfd);
        } else {
            int *sarg = (int *)malloc(sizeof(int));
            *sarg = slot;
            pthread_t ctid;
            pthread_attr_t attr;
            pthread_attr_init(&attr);
            pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
            if (pthread_create(&ctid, &attr, client_send_thread, sarg) != 0) {
                free(sarg);
                pthread_mutex_lock(&g_cli_mtx);
                free(g_clients[slot].ring);
                g_clients[slot].ring = NULL;
                g_clients[slot].active = false;
                pthread_mutex_unlock(&g_cli_mtx);
                close(cfd);
            } else {
                hal_video_request_idr();
                printf("[HTTP] Client %s connected (slot %d)\n", inet_ntoa(cli_addr.sin_addr), slot);
                fflush(stdout);
            }
            pthread_attr_destroy(&attr);
        }
    }
    return NULL;
}

int stream_http_client_count(void) {
    int ncli = 0;
    pthread_mutex_lock(&g_cli_mtx);
    for (int i = 0; i < MAX_CLIENTS; i++) if (g_clients[i].active) ncli++;
    pthread_mutex_unlock(&g_cli_mtx);
    return ncli;
}
