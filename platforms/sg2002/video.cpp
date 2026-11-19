/* Sophgo SG2002 (CV181x) video pipeline: sensor -> VI/ISP -> VPSS -> VENC.
 *   VPSS chn 0 : full-size YUV for the H.264 encoder
 *   VPSS chn 1 : 320x224 RGB888 tap for the TPU (hardware scaled, no CPU cost) */
#include "hal/video.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/runtime.h"

extern "C" {
#include "cvi_buffer.h"
#include "sample_comm.h"
#include "cvi_ae.h"
#include "cvi_awb.h"
#include "cvi_comm_3a.h"
#include "cvi_isp.h"
}

static const VPSS_GRP vpss_grp = 0;
static const VPSS_CHN vpss_chn = 0;
static const VENC_CHN venc_chn = 0;
static VENC_CHN g_venc_chn = 0;
static SAMPLE_VI_CONFIG_S stViConfig;
static bool vpss_chn1_enabled = false;

/* Encoder output of the frame currently handed to the core (single consumer). */
static VENC_PACK_S packs[16];
static VENC_STREAM_S stStream;
static uint8_t *merge_buf = NULL;
static size_t merge_cap = 0;

/* AI tap frame currently handed to the core (single consumer). */
static VIDEO_FRAME_INFO_S s_ai_frame;
static void *s_ai_vir = NULL;
static CVI_U32 s_ai_size = 0;

bool hal_video_init(const HalVideoConfig *cfg) {
    int out_w = cfg->out_w;
    int out_h = cfg->out_h;
    int bitrate_kbps = cfg->bitrate_kbps;

    CVI_VB_Exit();
    CVI_SYS_Exit();

    SAMPLE_INI_CFG_S stIniCfg;
    memset(&stIniCfg, 0, sizeof(stIniCfg));
    SAMPLE_COMM_VI_ParseIni(&stIniCfg);

    memset(&stViConfig, 0, sizeof(stViConfig));
    if (SAMPLE_COMM_VI_IniToViCfg(&stIniCfg, &stViConfig) != CVI_SUCCESS) {
        fprintf(stderr, "[ERR] IniToViCfg failed\n");
        return false;
    }

    PIC_SIZE_E enPicSize;
    SIZE_S stViSize;
    if (SAMPLE_COMM_VI_GetSizeBySensor(stIniCfg.enSnsType[0], &enPicSize) != CVI_SUCCESS ||
        SAMPLE_COMM_SYS_GetPicSize(enPicSize, &stViSize) != CVI_SUCCESS) {
        fprintf(stderr, "[ERR] GetSizeBySensor failed\n");
        return false;
    }

    VB_CONFIG_S stVbConf;
    memset(&stVbConf, 0, sizeof(stVbConf));
    stVbConf.u32MaxPoolCnt = 3;
    stVbConf.astCommPool[0].u32BlkSize = COMMON_GetPicBufferSize(
        stViSize.u32Width, stViSize.u32Height, SAMPLE_PIXEL_FORMAT,
        DATA_BITWIDTH_8, COMPRESS_MODE_NONE, DEFAULT_ALIGN);
    stVbConf.astCommPool[0].u32BlkCnt = 4;
    stVbConf.astCommPool[0].enRemapMode = VB_REMAP_MODE_CACHED;

    stVbConf.astCommPool[1].u32BlkSize = COMMON_GetPicBufferSize(
        (CVI_U32)out_w, (CVI_U32)out_h, SAMPLE_PIXEL_FORMAT,
        DATA_BITWIDTH_8, COMPRESS_MODE_NONE, DEFAULT_ALIGN);
    stVbConf.astCommPool[1].u32BlkCnt = 4;
    stVbConf.astCommPool[1].enRemapMode = VB_REMAP_MODE_CACHED;

    stVbConf.astCommPool[2].u32BlkSize = COMMON_GetPicBufferSize(
        320, 224, PIXEL_FORMAT_RGB_888,
        DATA_BITWIDTH_8, COMPRESS_MODE_NONE, DEFAULT_ALIGN);
    stVbConf.astCommPool[2].u32BlkCnt = 3;
    stVbConf.astCommPool[2].enRemapMode = VB_REMAP_MODE_CACHED;

    if (SAMPLE_COMM_SYS_Init(&stVbConf) != CVI_SUCCESS) return false;
    if (SAMPLE_PLAT_VI_INIT(&stViConfig) != CVI_SUCCESS) return false;

    SIZE_S stOutSize = {(CVI_U32)out_w, (CVI_U32)out_h};
    VENC_GOP_ATTR_S stGopAttr;
    VENC_CHN_ATTR_S stVencChnAttr;
    VENC_RECV_PIC_PARAM_S stRecvParam;

    if (SAMPLE_PLAT_VPSS_INIT(vpss_grp, stViSize, stOutSize) != CVI_SUCCESS) return false;
    {
        VPSS_CHN_ATTR_S stVpssChnAttr;
        if (CVI_VPSS_GetChnAttr(vpss_grp, vpss_chn, &stVpssChnAttr) == CVI_SUCCESS) {
            stVpssChnAttr.u32Depth = 2;
            CVI_VPSS_SetChnAttr(vpss_grp, vpss_chn, &stVpssChnAttr);
        }
        /* Enable VPSS Chn 1 for hardware 320x224 RGB_888 scaling (zero CPU overhead for AI) */
        VPSS_CHN_ATTR_S stAiChnAttr;
        memset(&stAiChnAttr, 0, sizeof(stAiChnAttr));
        stAiChnAttr.u32Width = 320;
        stAiChnAttr.u32Height = 224;
        stAiChnAttr.enVideoFormat = VIDEO_FORMAT_LINEAR;
        stAiChnAttr.enPixelFormat = PIXEL_FORMAT_RGB_888;
        stAiChnAttr.stFrameRate.s32SrcFrameRate = 30;
        stAiChnAttr.stFrameRate.s32DstFrameRate = 15;
        stAiChnAttr.u32Depth = 1;
        stAiChnAttr.bMirror = stVpssChnAttr.bMirror;
        stAiChnAttr.bFlip = stVpssChnAttr.bFlip;
        stAiChnAttr.stAspectRatio.enMode = ASPECT_RATIO_NONE;
        if (CVI_VPSS_SetChnAttr(vpss_grp, 1, &stAiChnAttr) == CVI_SUCCESS &&
            CVI_VPSS_EnableChn(vpss_grp, 1) == CVI_SUCCESS) {
            vpss_chn1_enabled = true;
            printf("[lichee_cam_c] VPSS Chn 1 enabled: 320x224 RGB_888 for TPU AI\n");
        } else {
            fprintf(stderr, "[WARN] VPSS Chn 1 enable failed\n");
        }
    }
    if (SAMPLE_COMM_VI_Bind_VPSS(0, 0, vpss_grp) != CVI_SUCCESS) return false;
    if (SAMPLE_COMM_VENC_GetGopAttr(VENC_GOPMODE_NORMALP, &stGopAttr) != CVI_SUCCESS) return false;

    commonInputCfg stCic;
    SAMPLE_COMM_VENC_InitCommonInputCfg(&stCic);
    SAMPLE_COMM_VENC_SetModParam(&stCic);

    memset(&stVencChnAttr, 0, sizeof(stVencChnAttr));
    stVencChnAttr.stVencAttr.enType = PT_H264;
    stVencChnAttr.stVencAttr.u32MaxPicWidth = (CVI_U32)out_w;
    stVencChnAttr.stVencAttr.u32MaxPicHeight = (CVI_U32)out_h;
    stVencChnAttr.stVencAttr.u32PicWidth = (CVI_U32)out_w;
    stVencChnAttr.stVencAttr.u32PicHeight = (CVI_U32)out_h;
    stVencChnAttr.stVencAttr.u32BufSize = 1024 * 1024;
    stVencChnAttr.stVencAttr.u32Profile = 0; /* Baseline/Main */
    stVencChnAttr.stVencAttr.bByFrame = CVI_TRUE;
    stVencChnAttr.stVencAttr.bEsBufQueueEn = CVI_TRUE;
    stVencChnAttr.stVencAttr.bIsoSendFrmEn = CVI_TRUE;
    stVencChnAttr.stRcAttr.enRcMode = VENC_RC_MODE_H264CBR;
    stVencChnAttr.stRcAttr.stH264Cbr.u32Gop = (CVI_U32)cfg->gop;
    stVencChnAttr.stRcAttr.stH264Cbr.u32StatTime = 2;
    stVencChnAttr.stRcAttr.stH264Cbr.u32SrcFrameRate = 30;
    stVencChnAttr.stRcAttr.stH264Cbr.fr32DstFrameRate = 30;
    stVencChnAttr.stRcAttr.stH264Cbr.u32BitRate = (CVI_U32)bitrate_kbps;
    stVencChnAttr.stGopAttr = stGopAttr;

    if (CVI_VENC_CreateChn(venc_chn, &stVencChnAttr) != CVI_SUCCESS) {
        fprintf(stderr, "[ERR] CVI_VENC_CreateChn(H264) failed\n");
        return false;
    }
    {
        VENC_RC_PARAM_S stRcParam;
        if (CVI_VENC_GetRcParam(venc_chn, &stRcParam) == CVI_SUCCESS) {
            stRcParam.stParamH264Cbr.u32MaxIprop = 8;
            stRcParam.stParamH264Cbr.u32MinIprop = 1;
            CVI_VENC_SetRcParam(venc_chn, &stRcParam);
        }
    }
    stRecvParam.s32RecvPicNum = -1;
    if (CVI_VENC_StartRecvFrame(venc_chn, &stRecvParam) != CVI_SUCCESS) return false;
    g_venc_chn = venc_chn;
    return true;
}

void hal_video_deinit(void) {
    free(merge_buf);
    SAMPLE_COMM_VENC_Stop(venc_chn);
    SAMPLE_COMM_VI_UnBind_VPSS(0, 0, vpss_grp);
    {
        CVI_BOOL abChnEnable[VPSS_MAX_PHY_CHN_NUM] = {0};
        abChnEnable[0] = CVI_TRUE;
        abChnEnable[1] = vpss_chn1_enabled ? CVI_TRUE : CVI_FALSE;
        SAMPLE_COMM_VPSS_Stop(vpss_grp, abChnEnable);
    }
    SAMPLE_COMM_VI_DestroyIsp(&stViConfig);
    SAMPLE_COMM_VI_DestroyVi(&stViConfig);
    SAMPLE_COMM_SYS_Exit();
    merge_buf = NULL;
    merge_cap = 0;
}

HalReadResult hal_video_read_encoded(HalEncodedFrame *out) {
    out->data = NULL;
    out->len = 0;
    out->pts_us = 0;

    VIDEO_FRAME_INFO_S stFrame;
    memset(&stFrame, 0, sizeof(stFrame));
    CVI_S32 fret = CVI_VPSS_GetChnFrame(vpss_grp, vpss_chn, &stFrame, 1000);
    if (fret != CVI_SUCCESS) {
        if (!g_running) return HAL_READ_STOP;
        fprintf(stderr, "[WARN] CVI_VPSS_GetChnFrame ret=0x%x\n", (unsigned)fret);
        usleep(10000);
        return HAL_READ_RETRY;
    }
    out->pts_us = stFrame.stVFrame.u64PTS;
    CVI_S32 sret = CVI_VENC_SendFrame(venc_chn, &stFrame, 1000);
    CVI_VPSS_ReleaseChnFrame(vpss_grp, vpss_chn, &stFrame);
    if (sret != CVI_SUCCESS) {
        fprintf(stderr, "[WARN] CVI_VENC_SendFrame ret=0x%x\n", (unsigned)sret);
        usleep(10000);
        return HAL_READ_RETRY;
    }

    memset(&stStream, 0, sizeof(stStream));
    stStream.pstPack = packs;
    CVI_S32 gret = CVI_VENC_GetStream(venc_chn, &stStream, 1000);
    if (gret != CVI_SUCCESS) {
        fprintf(stderr, "[WARN] CVI_VENC_GetStream ret=0x%x\n", (unsigned)gret);
        return HAL_READ_RETRY;
    }

    size_t total_len = 0;
    for (CVI_U32 i = 0; i < stStream.u32PackCount; i++) {
        total_len += (size_t)(stStream.pstPack[i].u32Len - stStream.pstPack[i].u32Offset);
    }

    if (stStream.u32PackCount == 1) {
        out->data = stStream.pstPack[0].pu8Addr + stStream.pstPack[0].u32Offset;
    } else if (stStream.u32PackCount > 1 && total_len > 0) {
        if (total_len > merge_cap) {
            uint8_t *nb = (uint8_t *)realloc(merge_buf, total_len);
            if (nb) { merge_buf = nb; merge_cap = total_len; }
        }
        if (merge_buf && total_len <= merge_cap) {
            size_t off = 0;
            for (CVI_U32 i = 0; i < stStream.u32PackCount; i++) {
                uint8_t *p = stStream.pstPack[i].pu8Addr + stStream.pstPack[i].u32Offset;
                size_t l = (size_t)(stStream.pstPack[i].u32Len - stStream.pstPack[i].u32Offset);
                memcpy(merge_buf + off, p, l);
                off += l;
            }
            out->data = merge_buf;
        }
    }
    out->len = total_len;
    return HAL_READ_OK;
}

void hal_video_release_encoded(void) {
    CVI_VENC_ReleaseStream(venc_chn, &stStream);
}

void hal_video_request_idr(void) {
    CVI_VENC_RequestIDR(g_venc_chn, CVI_TRUE);
}

int hal_video_set_bitrate(int kbps) {
    VENC_CHN_ATTR_S attr;
    if (CVI_VENC_GetChnAttr(g_venc_chn, &attr) != CVI_SUCCESS) return HAL_ERR_GET;
    attr.stRcAttr.stH264Cbr.u32BitRate = (CVI_U32)kbps;
    if (CVI_VENC_SetChnAttr(g_venc_chn, &attr) != CVI_SUCCESS) return HAL_ERR_SET;
    return HAL_OK;
}

int hal_video_set_gop(int gop) {
    VENC_CHN_ATTR_S attr;
    if (CVI_VENC_GetChnAttr(g_venc_chn, &attr) != CVI_SUCCESS) return HAL_ERR_GET;
    attr.stRcAttr.stH264Cbr.u32Gop = (CVI_U32)gop;
    if (CVI_VENC_SetChnAttr(g_venc_chn, &attr) != CVI_SUCCESS) return HAL_ERR_SET;
    return HAL_OK;
}

bool hal_video_acquire_ai_frame(HalRgbFrame *out, int timeout_ms) {
    memset(&s_ai_frame, 0, sizeof(s_ai_frame));
    if (CVI_VPSS_GetChnFrame(0, 1, &s_ai_frame, timeout_ms) != CVI_SUCCESS) return false;

    s_ai_size = s_ai_frame.stVFrame.u32Stride[0] * s_ai_frame.stVFrame.u32Height;
    s_ai_vir = CVI_SYS_MmapCache(s_ai_frame.stVFrame.u64PhyAddr[0], s_ai_size);
    if (s_ai_vir) {
        CVI_SYS_IonInvalidateCache(s_ai_frame.stVFrame.u64PhyAddr[0], s_ai_vir, s_ai_size);
    }
    out->data = (const uint8_t *)s_ai_vir;
    out->width = (int)s_ai_frame.stVFrame.u32Width;
    out->height = (int)s_ai_frame.stVFrame.u32Height;
    out->stride = (int)s_ai_frame.stVFrame.u32Stride[0];
    return true;
}

void hal_video_release_ai_frame(void) {
    if (s_ai_vir) {
        CVI_SYS_Munmap(s_ai_vir, s_ai_size);
        s_ai_vir = NULL;
    }
    CVI_VPSS_ReleaseChnFrame(0, 1, &s_ai_frame);
}
