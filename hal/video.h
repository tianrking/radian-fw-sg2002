#pragma once
/* Video pipeline HAL: sensor -> ISP -> scaler -> H.264 encoder, plus a small RGB tap for AI.
 *
 * One implementation per chip, under platforms/<chip>/. The firmware runs a single pipeline
 * with one consumer of the encoded stream (the main loop) and one consumer of AI frames (the
 * AI worker thread), so the "current frame" of each is owned by the platform. */
#include <stddef.h>
#include <stdint.h>

struct HalVideoConfig {
    int out_w;        /* encoded picture width */
    int out_h;        /* encoded picture height */
    int bitrate_kbps; /* H.264 CBR target */
    int gop;          /* keyframe interval in frames */
};

/* Bring the whole pipeline up / down. init returns false on failure (the platform logs why). */
bool hal_video_init(const HalVideoConfig *cfg);
void hal_video_deinit(void);

/* ---------------- Encoded stream (main loop) ---------------- */
enum HalReadResult {
    HAL_READ_OK = 0,    /* frame filled in; call hal_video_release_encoded() when done with it */
    HAL_READ_RETRY = 1, /* transient failure, already logged and backed off; call again */
    HAL_READ_STOP = 2   /* the process is shutting down; leave the loop */
};

struct HalEncodedFrame {
    const uint8_t *data; /* one H.264 access unit (Annex-B); NULL if there is nothing to send */
    size_t len;          /* bytes the encoder produced for this frame */
    uint64_t pts_us;     /* hardware capture timestamp, 0 if unknown; set on OK and on RETRY */
};

/* Capture one frame, encode it and hand out the bitstream. Blocks up to ~1 s per stage. */
HalReadResult hal_video_read_encoded(HalEncodedFrame *out);
void hal_video_release_encoded(void);

/* ---------------- Encoder runtime control (any thread) ---------------- */
enum {
    HAL_OK = 0,
    HAL_ERR_GET = -1, /* reading the current encoder settings failed */
    HAL_ERR_SET = -2  /* applying the new encoder settings failed */
};

void hal_video_request_idr(void);
int hal_video_set_bitrate(int kbps);
int hal_video_set_gop(int gop);

/* ---------------- AI frame tap (AI worker thread) ---------------- */
struct HalRgbFrame {
    const uint8_t *data; /* packed, 3 bytes per pixel; NULL if the frame could not be mapped */
    int width;
    int height;
    int stride; /* bytes per row */
};

/* Returns false if no frame arrived within timeout_ms. After a true return the caller must
 * call hal_video_release_ai_frame(), even when out->data is NULL. */
bool hal_video_acquire_ai_frame(HalRgbFrame *out, int timeout_ms);
void hal_video_release_ai_frame(void);
