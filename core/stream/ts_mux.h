#pragma once
/* Minimal MPEG-TS muxer: PAT + PMT + one H.264 PES stream (PID 0x0100, PCR on the same PID). */
#include <stddef.h>
#include <stdint.h>

/* True if the Annex-B access unit contains an IDR slice or an SPS. */
bool is_h264_idr(const uint8_t *data, size_t len);

/* Packs one access unit into 188-byte TS packets (PAT + PMT are prepended on keyframes).
 * Returns a malloc'd buffer of *out_len bytes that the caller frees, or NULL if out of memory. */
uint8_t *ts_mux_frame(const uint8_t *nal_data, size_t nal_len, uint64_t pts_90k, bool key,
                      size_t *out_len);
