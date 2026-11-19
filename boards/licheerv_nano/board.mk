# Sipeed LicheeRV Nano (SG2002) with the GC4653 camera module.

# Chip on this board; selects platforms/<chip>/.
BOARD_PLATFORM := sg2002

# Name of the firmware binary. boards/licheerv_nano/rootfs/start_ap_cam.sh launches it by
# this name, so change both together.
TARGET_NAME := lichee_cam_rtsp

# Image sensor.
BOARD_DEFS        := -DSENSOR_GCORE_GC4653
BOARD_SENSOR_LIBS := -lsns_full -lsns_gc4653
