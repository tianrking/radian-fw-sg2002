# Radian SG2002

**Reference camera firmware for OpenRadian on Sophgo SG2002.**

The camera application uses the vendor media pipeline to capture and encode video, serve a local preview, run hardware-accelerated AI, and exchange controls and results with the mobile app.

| Reference hardware | Verified workflow |
| --- | --- |
| Sipeed LicheeRV Nano · SG2002 · GC4653 | Android connection, 720p H.264 preview, AI model discovery and CLIP search with coarse 8 × 8 regions |

The application runs on a board image with matching SDK libraries, kernel, and drivers. Obtain those from the board SDK. The [Radian device protocol](https://github.com/tianrking/radian-protocol) is the shared contract for clients and other firmware projects.

## Build

Use Linux or WSL, the RISC-V musl cross-toolchain, the LicheeRV Nano SDK, and the matching board libraries. Pass the paths into Make.

```sh
make BOARD=licheerv_nano \
  CROSS=/path/to/toolchain/bin/riscv64-unknown-linux-musl- \
  SDK_ROOT=/path/to/LicheeRV-Nano-Build \
  VENDOR_LIB_DIR=/path/to/board_libs
```

The application is built as `out/licheerv_nano/lichee_cam_rtsp`. Use the same build variables with `make ai_replay` to build the replay tool at `out/licheerv_nano/ai_replay`. Object files are placed under `/tmp/opendive_obj/<board>/`.

## Deploy on LicheeRV Nano

| Source | Device location |
| --- | --- |
| `out/licheerv_nano/lichee_cam_rtsp` | `/root/lichee_cam_rtsp` |
| `boards/licheerv_nano/rootfs/start_ap_cam.sh` | `/root/start_ap_cam.sh` |
| `boards/licheerv_nano/rootfs/S99opendive` | `/etc/init.d/S99opendive` |
| Device model files, labels and CLIP vocabulary | `/root/models/` |

The boot script configures the camera hotspot and supervises the application. After replacing the binary on a test board, `killall lichee_cam_rtsp` lets the supervisor restart it. This interrupts the active preview.

```text
lichee_cam_rtsp [width height [http_port [bitrate_kbps [udp_ip [udp_port [control_port]]]]]]
Defaults:        1280  720     8554        2000         unset   8555      8556
```

## Verify

**Read-only discovery.** Use the protocol repository’s [capability probe](https://github.com/tianrking/radian-protocol/blob/main/tools/check_caps.py) to validate `GET_CAPS` on a camera in use.

**Saved-frame inference.** On the target runtime, use `ai_replay` with a headerless RGB888 frame (width × height × 3 bytes). Compare results from the same frame and model when changing preprocessing or postprocessing.

```sh
./ai_replay coco.rgb 320 224 1280 720 0.25 0.45 /root/models/clip_prompts.bin yolo11n pose seg
```

**Protocol regression.** Run the following against a dedicated test camera. It changes camera settings and replaces the custom search vocabulary. Back up `/root/models/clip_user.bin` if needed and disconnect the app, since UDP preview and AI events each use a single destination.

```sh
OD_HOST=192.168.88.1 python3 tools/proto_check/proto_check.py report.txt
```

Use `OD_CTRL` and `OD_HTTP` to test alternate control and HTTP ports. The report normalizes frame- and time-dependent values for comparisons between firmware builds.

## Source map

| Directory | Responsibility |
| --- | --- |
| `app/` and `common/` | Process startup, runtime flags, paths, and clock |
| `core/` | Command handling, MPEG-TS streaming, AI preprocessing and results, inference scheduling, and camera settings |
| `hal/` and `platforms/sg2002/` | Local interfaces and SG2002 SDK integration |
| `boards/licheerv_nano/` | Sensor and board configuration, startup scripts |
| `tools/` | Prompt encoding, saved-frame inference, and protocol checks |

Board variants can specify `BOARD_PLATFORM`, `TARGET_NAME`, `BOARD_DEFS`, and `BOARD_SENSOR_LIBS` in `boards/<board>/board.mk`. The existing HAL is internal to the SG2002 firmware. Other chip families implement the shared protocol in their own firmware.

[Project overview](https://github.com/tianrking/.github/blob/main/profile/README.md) · [Android app](https://github.com/tianrking/radian-android) · [Protocol entry point](protocol/PROTOCOL.md)
