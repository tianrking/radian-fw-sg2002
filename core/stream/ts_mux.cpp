#include "core/stream/ts_mux.h"

#include <stdlib.h>
#include <string.h>

/* ---------------- Minimal MPEG-TS Muxer (PAT + PMT + H.264 PES) ---------------- */
static uint32_t crc32_mpeg2(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i] << 24;
        for (int b = 0; b < 8; b++) {
            crc = (crc & 0x80000000u) ? ((crc << 1) ^ 0x04C11DB7u) : (crc << 1);
        }
    }
    return crc;
}

static void build_pat(uint8_t pkt[188], uint8_t cc) {
    memset(pkt, 0xFF, 188);
    pkt[0] = 0x47;
    pkt[1] = 0x40;
    pkt[2] = 0x00;
    pkt[3] = 0x10 | (cc & 0x0F);
    pkt[4] = 0x00; /* pointer_field */
    uint8_t *s = pkt + 5;
    s[0] = 0x00; /* table_id = PAT */
    s[1] = 0xB0;
    s[2] = 13;   /* section_length = 13 */
    s[3] = 0x00; s[4] = 0x01; /* transport_stream_id */
    s[5] = 0xC1;
    s[6] = 0x00; s[7] = 0x00;
    s[8] = 0x00; s[9] = 0x01; /* program_number = 1 */
    s[10] = 0xE0 | 0x10;      /* PMT PID = 0x1000 */
    s[11] = 0x00;
    uint32_t crc = crc32_mpeg2(s, 12);
    s[12] = (crc >> 24) & 0xFF;
    s[13] = (crc >> 16) & 0xFF;
    s[14] = (crc >> 8) & 0xFF;
    s[15] = crc & 0xFF;
}

static void build_pmt(uint8_t pkt[188], uint8_t cc) {
    memset(pkt, 0xFF, 188);
    pkt[0] = 0x47;
    pkt[1] = 0x50; /* PID = 0x1000, PUSI = 1 */
    pkt[2] = 0x00;
    pkt[3] = 0x10 | (cc & 0x0F);
    pkt[4] = 0x00; /* pointer_field */
    uint8_t *s = pkt + 5;
    s[0] = 0x02; /* table_id = PMT */
    s[1] = 0xB0;
    s[2] = 18;   /* section_length = 18 */
    s[3] = 0x00; s[4] = 0x01; /* program_number = 1 */
    s[5] = 0xC1;
    s[6] = 0x00; s[7] = 0x00;
    s[8] = 0xE1; s[9] = 0x00; /* PCR PID = 0x0100 */
    s[10] = 0xF0; s[11] = 0x00;
    s[12] = 0x1B; /* stream_type = 0x1B (H.264) */
    s[13] = 0xE1; s[14] = 0x00; /* elementary_PID = 0x0100 */
    s[15] = 0xF0; s[16] = 0x00;
    uint32_t crc = crc32_mpeg2(s, 17);
    s[17] = (crc >> 24) & 0xFF;
    s[18] = (crc >> 16) & 0xFF;
    s[19] = (crc >> 8) & 0xFF;
    s[20] = crc & 0xFF;
}

static uint8_t g_pat_cc = 0;
static uint8_t g_pmt_cc = 0;
static uint8_t g_vid_cc = 0;

bool is_h264_idr(const uint8_t *data, size_t len) {
    for (size_t i = 0; i + 4 < len; i++) {
        if (data[i] == 0 && data[i + 1] == 0) {
            size_t sc = (data[i + 2] == 1) ? 3 : ((data[i + 2] == 0 && data[i + 3] == 1) ? 4 : 0);
            if (sc > 0 && i + sc < len) {
                uint8_t nalu = data[i + sc] & 0x1F;
                if (nalu == 5 || nalu == 7) return true;
                i += sc;
            }
        }
    }
    return false;
}

uint8_t *ts_mux_frame(const uint8_t *nal_data, size_t nal_len, uint64_t pts_90k, bool key,
                      size_t *out_len) {
    static const uint8_t kAud[6] = {0x00, 0x00, 0x00, 0x01, 0x09, 0xF0};

    /* Build TS buffer for this frame: PAT + PMT (on keyframe) + PES packets + H.264 AUD */
    size_t max_pkts = (nal_len + 14 + sizeof(kAud) + 183) / 184 + 4;
    uint8_t *ts_buf = (uint8_t *)malloc(max_pkts * 188);
    if (!ts_buf) return NULL;
    size_t ts_off = 0;

    if (key) {
        build_pat(ts_buf + ts_off, g_pat_cc++);
        ts_off += 188;
        build_pmt(ts_buf + ts_off, g_pmt_cc++);
        ts_off += 188;
    }

    uint64_t pes_pts = pts_90k + 18000; /* 200ms lead over PCR so players never drop frames as late */
    size_t pes_len = 8 + nal_len + sizeof(kAud);
    uint16_t pes_len_field = (pes_len <= 65535) ? (uint16_t)pes_len : 0;
    uint8_t pes_hdr[14];
    pes_hdr[0] = 0x00; pes_hdr[1] = 0x00; pes_hdr[2] = 0x01;
    pes_hdr[3] = 0xE0; /* video stream id */
    pes_hdr[4] = (uint8_t)((pes_len_field >> 8) & 0xFF);
    pes_hdr[5] = (uint8_t)(pes_len_field & 0xFF);
    pes_hdr[6] = 0x80;
    pes_hdr[7] = 0x80; /* PTS present */
    pes_hdr[8] = 5;    /* PES header data length */
    pes_hdr[9]  = 0x21 | (((pes_pts >> 30) & 0x07) << 1);
    pes_hdr[10] = (pes_pts >> 22) & 0xFF;
    pes_hdr[11] = 0x01 | (((pes_pts >> 15) & 0x7F) << 1);
    pes_hdr[12] = (pes_pts >> 7) & 0xFF;
    pes_hdr[13] = 0x01 | ((pes_pts & 0x7F) << 1);

    size_t total_payload = sizeof(pes_hdr) + nal_len + sizeof(kAud);
    size_t pos = 0;
    bool first = true;

    while (pos < total_payload) {
        uint8_t *p = ts_buf + ts_off;
        size_t rem = total_payload - pos;
        size_t pcr_extra = first ? 8 : 0; /* adaptation field with PCR on first packet */
        size_t max_data = 184 - pcr_extra;
        size_t take = rem < max_data ? rem : max_data;
        size_t stuff = max_data - take;

        p[0] = 0x47;
        p[1] = (first ? 0x40 : 0x00) | 0x01; /* PID 0x0100 */
        p[2] = 0x00;

        size_t hdr_len = 4;
        if (first || stuff > 0) {
            p[3] = 0x30 | (g_vid_cc++ & 0x0F); /* adaptation + payload */
            size_t af_len = (pcr_extra > 0 ? 7 : 0) + stuff;
            if (af_len == 0) {
                p[4] = 0;
                hdr_len = 5;
            } else {
                p[4] = (uint8_t)af_len;
                if (first) {
                    p[5] = 0x10 | (key ? 0x40 : 0x00); /* PCR flag (+ random_access) */
                    uint64_t pcr_base = pts_90k;
                    p[6] = (pcr_base >> 25) & 0xFF;
                    p[7] = (pcr_base >> 17) & 0xFF;
                    p[8] = (pcr_base >> 9) & 0xFF;
                    p[9] = (pcr_base >> 1) & 0xFF;
                    p[10] = ((pcr_base & 1) << 7) | 0x7E;
                    p[11] = 0x00;
                    if (stuff > 0) memset(p + 12, 0xFF, stuff);
                    hdr_len = 12 + stuff;
                } else {
                    if (stuff == 1) {
                        p[4] = 0;
                        hdr_len = 5;
                    } else {
                        p[4] = (uint8_t)(stuff - 1);
                        p[5] = 0x00;
                        if (stuff > 2) memset(p + 6, 0xFF, stuff - 2);
                        hdr_len = 4 + stuff;
                    }
                }
            }
        } else {
            p[3] = 0x10 | (g_vid_cc++ & 0x0F);
        }

        /* Copy payload bytes from pes_hdr + nal_data + kAud */
        size_t space = 188 - hdr_len;
        size_t copied = 0;
        while (copied < space && pos < total_payload) {
            if (pos < sizeof(pes_hdr)) {
                size_t c = sizeof(pes_hdr) - pos;
                if (c > space - copied) c = space - copied;
                memcpy(p + hdr_len + copied, pes_hdr + pos, c);
                copied += c;
                pos += c;
            } else if (pos < sizeof(pes_hdr) + nal_len) {
                size_t npos = pos - sizeof(pes_hdr);
                size_t c = nal_len - npos;
                if (c > space - copied) c = space - copied;
                memcpy(p + hdr_len + copied, nal_data + npos, c);
                copied += c;
                pos += c;
            } else {
                size_t apos = pos - sizeof(pes_hdr) - nal_len;
                size_t c = sizeof(kAud) - apos;
                if (c > space - copied) c = space - copied;
                memcpy(p + hdr_len + copied, kAud + apos, c);
                copied += c;
                pos += c;
            }
        }
        ts_off += 188;
        first = false;
    }

    *out_len = ts_off;
    return ts_buf;
}
