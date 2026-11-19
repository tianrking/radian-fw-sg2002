#pragma once
/* Image tuning HAL. The core decides *what* the user asked for (switches, limits); each chip
 * decides *how* to get there with its own ISP, including the tuned strength values. */

struct HalIspEnhance {
    int aqua;   /* underwater colour correction on/off */
    int dehaze; /* dehaze on/off */
    int dnr;    /* low-light noise reduction on/off */
    int wb_k;   /* white balance colour temperature in kelvin, outside 1500..12000 = auto */
};

/* Apply the enhancement switches. Idempotent: always starts from the ISP's power-on tuning. */
bool hal_isp_apply_enhance(const HalIspEnhance *e);

struct HalIspExposure {
    int ev_x10;     /* exposure compensation in 0.1 EV steps */
    int shutter_us; /* longest allowed exposure time */
    int iso_max;    /* highest allowed ISO */
};

struct HalIspExposureResult {
    unsigned ev_bias;        /* compensation actually programmed, in the chip's own unit */
    unsigned shutter_max_us; /* exposure limit actually programmed */
    int rc_get;              /* chip return codes, for the log only */
    int rc_set;
};

/* Program the auto-exposure limits. Returns true if the chip accepted them. */
bool hal_isp_apply_exposure(const HalIspExposure *x, HalIspExposureResult *res);
