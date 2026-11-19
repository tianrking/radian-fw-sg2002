/* Sophgo SG2002 ISP tuning: AWB bias ("AquaColor"), saturation, dehaze, LDCI, TNR and AE limits.
 * The strength values are in Sophgo ISP units and were tuned on this chip. */
#include "hal/isp.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>

extern "C" {
#include "cvi_buffer.h"
#include "sample_comm.h"
#include "cvi_ae.h"
#include "cvi_awb.h"
#include "cvi_comm_3a.h"
#include "cvi_isp.h"
}

static pthread_mutex_t g_isp_mtx = PTHREAD_MUTEX_INITIALIZER;
static bool g_isp_base_captured = false;
static CVI_U8 g_base_rg_str = 128;
static CVI_U8 g_base_bg_str = 128;
static CVI_U16 g_base_ref_ct = 5000;
static CVI_U16 g_base_low_ct = 2500;
static CVI_U16 g_base_high_ct = 7500;
static CVI_U8 g_base_sat_auto[ISP_AUTO_ISO_STRENGTH_NUM];
static CVI_U8 g_base_sat_manual = 128;

static void capture_isp_baseline_once(void) {
    if (g_isp_base_captured) return;

    ISP_WB_ATTR_S wb;
    ISP_SATURATION_ATTR_S sat;
    memset(&wb, 0, sizeof(wb));
    memset(&sat, 0, sizeof(sat));

    if (CVI_ISP_GetWBAttr(0, &wb) == CVI_SUCCESS) {
        g_base_rg_str = (wb.stAuto.u8RGStrength > 0) ? wb.stAuto.u8RGStrength : 128;
        g_base_bg_str = (wb.stAuto.u8BGStrength > 0) ? wb.stAuto.u8BGStrength : 128;
        g_base_ref_ct = wb.stAuto.u16RefColorTemp;
        g_base_low_ct = wb.stAuto.u16LowColorTemp;
        g_base_high_ct = wb.stAuto.u16HighColorTemp;
    }
    if (CVI_ISP_GetSaturationAttr(0, &sat) == CVI_SUCCESS) {
        for (int i = 0; i < ISP_AUTO_ISO_STRENGTH_NUM; i++) {
            g_base_sat_auto[i] = sat.stAuto.Saturation[i];
        }
        g_base_sat_manual = sat.stManual.Saturation;
    } else {
        for (int i = 0; i < ISP_AUTO_ISO_STRENGTH_NUM; i++) {
            g_base_sat_auto[i] = 128;
        }
        g_base_sat_manual = 128;
    }
    g_isp_base_captured = true;
}

bool hal_isp_apply_enhance(const HalIspEnhance *e) {
    int aqua = e->aqua;
    int dehaze_en = e->dehaze;
    int dnr_en = e->dnr;
    int wb_k = e->wb_k;

    pthread_mutex_lock(&g_isp_mtx);
    capture_isp_baseline_once();

    ISP_DEHAZE_ATTR_S dehaze;
    ISP_LDCI_ATTR_S ldci;
    ISP_TNR_ATTR_S tnr;
    ISP_WB_ATTR_S wb;
    ISP_SATURATION_ATTR_S sat;
    memset(&dehaze, 0, sizeof(dehaze));
    memset(&ldci, 0, sizeof(ldci));
    memset(&tnr, 0, sizeof(tnr));
    memset(&wb, 0, sizeof(wb));
    memset(&sat, 0, sizeof(sat));

    CVI_ISP_GetDehazeAttr(0, &dehaze);
    CVI_ISP_GetLDCIAttr(0, &ldci);
    CVI_ISP_GetTNRAttr(0, &tnr);
    CVI_ISP_GetWBAttr(0, &wb);
    CVI_ISP_GetSaturationAttr(0, &sat);

    /* Keep dynamic AWB active; apply non-stacking AquaColor red/blue preference */
    wb.bByPass = CVI_FALSE;
    wb.enOpType = OP_TYPE_AUTO;
    wb.stAuto.bEnable = CVI_TRUE;
    if (aqua > 0) {
        wb.stAuto.u8RGStrength = (CVI_U8)std::min(255, (int)g_base_rg_str + 44);
        wb.stAuto.u8BGStrength = (CVI_U8)std::max(32, (int)g_base_bg_str - 28);
    } else {
        wb.stAuto.u8RGStrength = g_base_rg_str;
        wb.stAuto.u8BGStrength = g_base_bg_str;
    }

    if (wb_k >= 1500 && wb_k <= 12000) {
        wb.stAuto.u16RefColorTemp = (CVI_U16)wb_k;
        wb.stAuto.u16LowColorTemp = (CVI_U16)std::max(1500, wb_k - 300);
        wb.stAuto.u16HighColorTemp = (CVI_U16)std::min(12000, wb_k + 300);
    } else {
        wb.stAuto.u16RefColorTemp = g_base_ref_ct;
        wb.stAuto.u16LowColorTemp = g_base_low_ct;
        wb.stAuto.u16HighColorTemp = g_base_high_ct;
    }

    int sat_boost = (aqua > 0) ? 18 : 0;
    for (int i = 0; i < ISP_AUTO_ISO_STRENGTH_NUM; i++) {
        sat.stAuto.Saturation[i] = (CVI_U8)std::min(255, (int)g_base_sat_auto[i] + sat_boost);
    }
    sat.stManual.Saturation = (CVI_U8)std::min(255, (int)g_base_sat_manual + sat_boost);

    dehaze.Enable = (aqua > 0 || dehaze_en > 0) ? CVI_TRUE : CVI_FALSE;
    dehaze.enOpType = OP_TYPE_MANUAL;
    dehaze.stManual.Strength = (dehaze_en > 0 && aqua > 0) ? 85 : (dehaze_en > 0 ? 80 : (aqua > 0 ? 55 : 0));

    ldci.Enable = (aqua > 0 || dehaze_en > 0 || dnr_en > 0) ? CVI_TRUE : CVI_FALSE;
    ldci.enOpType = OP_TYPE_MANUAL;
    ldci.stManual.LdciStrength = dehaze_en > 0 ? 190 : (dnr_en > 0 ? 170 : (aqua > 0 ? 160 : 128));

    tnr.Enable = CVI_TRUE;
    tnr.enOpType = OP_TYPE_AUTO;

    CVI_S32 r1 = CVI_ISP_SetDehazeAttr(0, &dehaze);
    CVI_S32 r2 = CVI_ISP_SetLDCIAttr(0, &ldci);
    CVI_S32 r3 = CVI_ISP_SetTNRAttr(0, &tnr);
    CVI_S32 r4 = CVI_ISP_SetWBAttr(0, &wb);
    CVI_S32 r5 = CVI_ISP_SetSaturationAttr(0, &sat);
    pthread_mutex_unlock(&g_isp_mtx);

    printf("[ISP] Pipeline aqua=%d dehaze=%d(str=%u) ldci=%d(str=%u) dnr=%d wb=%dK rg=%u bg=%u rc=(%d,%d,%d,%d,%d)\n",
           aqua, dehaze.Enable, dehaze.stManual.Strength, ldci.Enable, ldci.stManual.LdciStrength,
           dnr_en, wb_k, wb.stAuto.u8RGStrength, wb.stAuto.u8BGStrength, r1, r2, r3, r4, r5);
    fflush(stdout);
    return true;
}

bool hal_isp_apply_exposure(const HalIspExposure *x, HalIspExposureResult *res) {
    int ev_x10 = x->ev_x10;
    int shutter_us = x->shutter_us;
    int iso_max = x->iso_max;

    pthread_mutex_lock(&g_isp_mtx);
    ISP_EXPOSURE_ATTR_S exp;
    memset(&exp, 0, sizeof(exp));
    CVI_S32 rc_get = CVI_ISP_GetExposureAttr(0, &exp);
    CVI_S32 rc_set = CVI_FAILURE;
    if (rc_get == CVI_SUCCESS) {
        exp.bByPass = CVI_FALSE;
        exp.enOpType = OP_TYPE_AUTO;

        int ev_clamped = std::max(-30, std::min(30, ev_x10));
        int bias = (int)(1024.0f * powf(2.0f, (float)ev_clamped / 10.0f) + 0.5f);
        bias = std::max(256, std::min(4096, bias));
        exp.stAuto.u16EVBias = (CVI_U16)bias;

        int sh_max = std::max(100, std::min(66667, shutter_us));
        exp.stAuto.stExpTimeRange.u32Min = 100;
        exp.stAuto.stExpTimeRange.u32Max = (CVI_U32)sh_max;

        int iso_clamped = std::max(100, std::min(12800, iso_max));
        exp.stAuto.enGainType = AE_TYPE_ISO;
        exp.stAuto.stISONumRange.u32Min = 100;
        exp.stAuto.stISONumRange.u32Max = (CVI_U32)iso_clamped;
        exp.stAuto.stSysGainRange.u32Min = 1024;
        exp.stAuto.stSysGainRange.u32Max = (CVI_U32)((iso_clamped / 100) * 1024);

        rc_set = CVI_ISP_SetExposureAttr(0, &exp);
    }
    pthread_mutex_unlock(&g_isp_mtx);

    res->ev_bias = exp.stAuto.u16EVBias;
    res->shutter_max_us = exp.stAuto.stExpTimeRange.u32Max;
    res->rc_get = rc_get;
    res->rc_set = rc_set;
    return (rc_get == CVI_SUCCESS && rc_set == CVI_SUCCESS);
}
