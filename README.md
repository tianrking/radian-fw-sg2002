# OpenDive 固件

OpenDive 运动相机的设备端程序：采集、编码、推流、端侧 AI，以及与 App 通信的控制协议。

一套代码支持多种芯片和载板。目前支持的硬件：

| 载板 | 芯片 | 目录 |
|---|---|---|
| Sipeed LicheeRV Nano（GC4653 摄像头） | Sophgo SG2002 | `boards/licheerv_nano` + `platforms/sg2002` |

本仓库只包含我们自己的应用程序。内核、驱动、系统镜像使用各芯片厂的 SDK，不在本仓库。

## 目录结构

```text
app/main.cpp            入口：解析参数、起线程、编码主循环
common/                 运行标志、时钟、设备上的路径
core/                   与芯片无关的全部逻辑
├── control/            UDP 控制协议（命令解析与应答）
├── stream/             MPEG-TS 封装，HTTP / UDP 分发
├── ai/                 检测库：预处理、各模型后处理、CLIP 提示词、结果 JSON
├── ai_service/         推理线程、精彩时刻
├── camera/             画质设置（状态在这里，寄存器操作在平台层）
└── app_state.*         线程间共享的运行状态
hal/                    core 调用的接口：video.h  isp.h  npu.h
platforms/<芯片>/       hal/ 在某个芯片上的实现，以及该芯片的工具链和 SDK 配置
boards/<载板>/          某块载板的传感器、程序名、开机脚本
protocol/PROTOCOL.md    与 App 之间的协议
tools/                  与芯片无关的工具（CLIP 提示词编码、ai_replay、proto_check）
```

### 分层规则

- `app/` `core/` `common/` 不得包含任何芯片厂头文件，也不得调用芯片厂 API。Makefile 编译这
  些目录时不带厂商头文件路径，违反会直接编译失败。
- 与芯片相关的代码只放在 `platforms/<芯片>/`，并且只通过 `hal/` 里声明的函数被调用。
- `platforms/` 可以使用 `common/` 和 `hal/`，不得依赖 `core/`。
- 协议行为只在 `core/` 实现一份，所有芯片共用。

## 编译

在 Linux（或 WSL）里编译。SG2002 需要：

| 内容 | 默认位置 | 覆盖方式 |
|---|---|---|
| 交叉工具链 | `~/lichee_tools/host-tools/gcc/riscv64-linux-musl-x86_64/bin/` | `make CROSS=<前缀>` |
| 厂商 SDK | `/mnt/f/a0_Licheenano/02_SDK/LicheeRV-Nano-Build` | `make SDK_ROOT=<路径>` |
| 板上动态库的拷贝 | `~/board_libs` | `make VENDOR_LIB_DIR=<路径>` |

```sh
make                 # 默认 BOARD=licheerv_nano，输出 out/licheerv_nano/lichee_cam_rtsp
make BOARD=<载板>    # 其它载板
make ai_replay       # 离线检测工具，输出 out/<载板>/ai_replay
make clean
```

中间文件放在 `/tmp/opendive_obj/<载板>/`。

## 部署到 LicheeRV Nano

| 文件 | 板上位置 |
|---|---|
| `out/licheerv_nano/lichee_cam_rtsp` | `/root/lichee_cam_rtsp` |
| `boards/licheerv_nano/rootfs/start_ap_cam.sh` | `/root/start_ap_cam.sh` |
| `boards/licheerv_nano/rootfs/S99opendive` | `/etc/init.d/S99opendive` |
| 模型、标签、CLIP 词库 | `/root/models/` |

开机后 `S99opendive` 调用 `start_ap_cam.sh`：建立 Wi-Fi 热点，然后循环拉起相机程序。
程序退出后 2 秒会被自动重启，所以替换 `/root/lichee_cam_rtsp` 后执行
`killall lichee_cam_rtsp` 即可生效。

命令行参数（均可省略）：

```text
lichee_cam_rtsp [宽 高 [HTTP端口 [码率kbps [UDP目标IP [UDP目标端口 [控制端口]]]]]]
缺省值：        1280 720  8554      2000      无         8555         8556
```

## 新增一种芯片

1. 建 `platforms/<芯片>/`，实现 `hal/video.h`、`hal/isp.h`、`hal/npu.h` 里声明的全部函数。
   每个头文件的注释说明了各函数的约定。
2. 写 `platforms/<芯片>/platform.mk`，定义：`CC` `CXX` `STRIP` `ARCH_FLAGS`
   `PLATFORM_INCS` `PLATFORM_SRCS` `PLATFORM_NPU_SRCS` `PLATFORM_SDK_C_DIR`
   `PLATFORM_SDK_C_SRCS` `PLATFORM_LDFLAGS`。可参照 `platforms/sg2002/platform.mk`。
3. 在模型注册表（参照 `platforms/sg2002/models.cpp`）里列出该芯片提供的模型和模型文件。
   App 通过 `AI LIST` 读到的就是这张表，没有的模型不列即可。
4. 建一个使用该芯片的载板目录（见下）。
5. 用 `ai_replay` 核对检测结果（见“验证”）。

`core/` 不需要改动。如果发现必须改 `core/` 才能支持新芯片，说明 `hal/` 接口缺了东西，应该
扩充接口，而不是在 `core/` 里写芯片判断。

## 新增一块载板

建 `boards/<载板>/board.mk`，定义：

| 变量 | 含义 |
|---|---|
| `BOARD_PLATFORM` | 载板上的芯片，对应 `platforms/` 下的目录名 |
| `TARGET_NAME` | 生成的程序名，需与该载板开机脚本里的名字一致 |
| `BOARD_DEFS` | 传给平台代码的编译宏，例如传感器型号 |
| `BOARD_SENSOR_LIBS` | 传感器驱动库 |

开机脚本等放在 `boards/<载板>/rootfs/`。

## 验证

`ai_replay` 用一张保存下来的 RGB 图片跑检测并打印结果 JSON，不经过摄像头，所以同一张图、
同一个模型的输出是确定的：

```sh
ai_replay <frame.rgb> <宽> <高> <输出宽> <输出高> <conf> <nms> <clip_prompts.bin> <模型>...
# 例：
ai_replay coco.rgb 320 224 1280 720 0.25 0.45 /root/models/clip_prompts.bin yolo11n pose seg
```

`frame.rgb` 是 RGB888 逐像素排列的原始数据（宽×高×3 字节）。改动检测代码或移植新芯片的
NPU 后，改动前后各跑一次并比较输出即可确认结果没有变化。

`tools/proto_check/proto_check.py` 从外部检查整套协议：逐条发送控制命令，拉取 UDP 和 HTTP
视频流并检查 TS 结构，订阅每个模型的 AI 结果，最后写出一份报告。与画面内容和时间有关的值
都被归一化，所以两个固件版本（或两种芯片）的报告可以直接 `diff`：

```sh
python3 proto_check.py report.txt        # 在设备上运行；或在 PC 上设 OD_HOST=<设备IP>
```

UDP 视频流和 AI 结果同一时间只发给一个客户端，App 连着时会干扰检查。可以先关掉 App，或者
把待测固件起在另一组端口上再检查：

```sh
lichee_cam_rtsp 1280 720 9554 1500 "" 8555 9556 &
OD_CTRL=9556 OD_HTTP=9554 python3 proto_check.py report.txt
```

协议检查会清空并写入测试用的自定义检索词。使用测试设备，或先备份设备上的 `/root/models/clip_user.bin`。

## 协议

见 [protocol/PROTOCOL.md](protocol/PROTOCOL.md)。
