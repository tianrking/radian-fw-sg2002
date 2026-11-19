#pragma once
/* Standard base64 decoding (RFC 4648 alphabet, '=' padding optional). */
#include <stddef.h>
#include <stdint.h>
#include <string>

/* Decodes src[0..len) into out. Returns false on any character outside the alphabet. */
static inline bool base64_decode(const char *src, size_t len, std::string &out) {
    out.clear();
    out.reserve(len * 3 / 4 + 3);
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)src[i];
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+' || c == '-') v = 62;
        else if (c == '/' || c == '_') v = 63;
        else if (c == '=') break;
        else return false;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((char)((acc >> bits) & 0xFF));
        }
    }
    return true;
}
