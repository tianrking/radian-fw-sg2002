#include "core/camera/isp_ctrl.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>

#include "core/app_state.h"
#include "hal/isp.h"

bool apply_isp_pipeline(void) {
    pthread_mutex_lock(&g_udp_mtx);
    int aqua = g_enh_aqua;
    int dehaze_en = g_enh_dehaze;
    int dnr_en = g_enh_dnr;
    int wb_k = g_wb_k;
    pthread_mutex_unlock(&g_udp_mtx);

    HalIspEnhance enh;
    enh.aqua = aqua;
    enh.dehaze = dehaze_en;
    enh.dnr = dnr_en;
    enh.wb_k = wb_k;
    hal_isp_apply_enhance(&enh);
    return true;
}

bool apply_isp_exposure(int wb_k, int ev_x10, int shutter_us, int iso_max) {
    pthread_mutex_lock(&g_udp_mtx);
    g_wb_k = wb_k;
    g_ev_x10 = ev_x10;
    g_shutter_us = shutter_us;
    g_iso_max = iso_max;
    pthread_mutex_unlock(&g_udp_mtx);

    HalIspExposure req;
    req.ev_x10 = ev_x10;
    req.shutter_us = shutter_us;
    req.iso_max = iso_max;
    HalIspExposureResult res;
    bool ok = hal_isp_apply_exposure(&req, &res);

    apply_isp_pipeline();
    printf("[ISP] Exposure wb=%dK ev=%.1f(bias=%u) shMax=%uus isoMax=%d rc=(%d,%d)\n",
           wb_k, ev_x10 / 10.0, res.ev_bias, res.shutter_max_us,
           iso_max, res.rc_get, res.rc_set);
    fflush(stdout);
    return ok;
}

bool apply_isp_preset(const char *preset) {
    pthread_mutex_lock(&g_udp_mtx);
    if (strcmp(preset, "aqua") == 0) {
        g_enh_aqua = 1;
    } else if (strcmp(preset, "dehaze") == 0) {
        g_enh_dehaze = 1;
    } else if (strcmp(preset, "night") == 0) {
        g_enh_dnr = 1;
    } else {
        g_enh_aqua = 0;
        g_enh_dehaze = 0;
        g_enh_dnr = 0;
        preset = "normal";
    }
    pthread_mutex_unlock(&g_udp_mtx);

    apply_isp_pipeline();

    pthread_mutex_lock(&g_ai_mtx);
    snprintf(g_isp_preset, sizeof(g_isp_preset), "%s", preset);
    pthread_mutex_unlock(&g_ai_mtx);
    printf("[ISP] Preset -> %s\n", preset);
    fflush(stdout);
    return true;
}
