#pragma once
/* Image tuning requested over the control protocol. The settings live in app_state; the
 * chip-specific register work is done by hal_isp_*. */
bool apply_isp_pipeline(void);
bool apply_isp_exposure(int wb_k, int ev_x10, int shutter_us, int iso_max);
bool apply_isp_preset(const char *preset);
