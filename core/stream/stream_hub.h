#pragma once
/* Fan-out of the muxed TS stream: up to 4 HTTP clients (per-client ring buffer + sender thread)
 * and one UDP push target (see g_udp_* in app_state). */
#include <stddef.h>
#include <stdint.h>

/* Thread entry. arg points at the listening TCP socket (int). */
void *http_accept_thread(void *arg);

/* Mux one encoded access unit and deliver it to every HTTP client and the UDP target. */
void broadcast_ts_frame(const uint8_t *nal_data, size_t nal_len, uint64_t pts_90k);

int stream_http_client_count(void);
