# OpenDive 设备协议 v1

本文档描述 OpenDive 固件与 App（`05_OpenDive_Android`）之间**当前已实现**的协议，内容与
`core/control/udp_ctrl.cpp`、`core/stream/`、`core/ai/ai_json.cpp` 的行为一一对应。
协议与芯片无关：任何芯片上的固件只要按本文档收发，App 就能连。

修改协议时，先改本文档，再改固件和 App。

## 1. 通道一览

| 通道 | 传输 | 默认端口 | 方向 | 内容 |
|---|---|---|---|---|
| 控制 | UDP | 8556 | App ⇄ 设备 | 文本命令，一问一答 |
| 视频（推） | UDP | 8555（App 侧，由 `START` 指定） | 设备 → App | MPEG-TS |
| 视频（拉） | HTTP/TCP | 8554 | 设备 → App | MPEG-TS，`http://<设备IP>:8554/live.ts` |
| AI 结果 | UDP | 8557（App 侧，由 `AI SUB` 指定） | 设备 → App | 每次推理一行 JSON |

设备 IP 和联网方式由载板决定，见 `boards/<board>/`。LicheeRV Nano 开机后自建热点
`opendive_ap_<MAC 后 6 位>`，密码 `12345678`，设备 IP `192.168.88.1`。

## 2. 控制通道

- 一个 UDP 包一条命令，ASCII 文本，最长 255 字节。末尾的空格、`\r`、`\n` 会被忽略。
- 设备把应答发回命令的来源地址和端口。应答以 `OK ` 或 `ERR ` 开头并以 `\n` 结尾；
  少数查询命令直接返回一行 JSON。
- 命令区分大小写。无法识别的命令返回 `ERR UNKNOWN`。

### 2.1 视频流

| 命令 | 应答 | 说明 |
|---|---|---|
| `START [port]` | `OK STARTED <ip>:<port>` | 开始向命令来源 IP 的 `port`（缺省 8555）推 UDP-TS，从下一个关键帧开始。若当前没有 AI 订阅者，同时把来源 IP 的 8557 设为 AI 订阅者。 |
| `PING` | `OK PONG <0\|1>` | 心跳。`1` 表示 UDP 推流进行中。**超过 8 秒没有 `PING`，设备停止 UDP 推流。** |
| `STOP` | `OK STOPPED` | 停止 UDP 推流，并取消 AI 订阅。 |
| `IDR` | `OK IDR` | 请求立即出一个关键帧。 |
| `BITRATE <kbps>` | `OK BITRATE <kbps>` | 码率，200–10000。越界返回 `ERR RANGE`；编码器拒绝时返回 `ERR GET_ATTR` 或 `ERR SET_ATTR`。 |
| `GOP <frames>` | `OK GOP <frames>` | 关键帧间隔，5–120。错误应答同上。 |

### 2.2 AI

| 命令 | 应答 | 说明 |
|---|---|---|
| `AI ON` | `OK AI ON model=<name>` | 打开推理，模式变为 `ai`。若没有订阅者，把来源 IP 的 8557 设为订阅者。 |
| `AI OFF` | `OK AI OFF` | 关闭推理，模式变为 `stream`。 |
| `AI LIST` | `{"models":["yolo11n",...],"current":"<name>"}` | 本设备支持的模型和当前模型。**不同芯片、不同产品返回的列表可以不同，App 应以此为准。** |
| `AI MODEL <name>` | `OK AI MODEL <name>` | 切换模型。不在 `AI LIST` 里返回 `ERR UNKNOWN_MODEL`；缺参数返回 `ERR MODEL_ARG`。 |
| `AI THRESH <conf> [nms]` | `OK AI THRESH <conf> <nms>` | 置信度阈值 0.05–0.95，越界返回 `ERR THRESH_RANGE`。NMS 阈值 0.10–0.95，可省略；越界时保持原值，不报错。应答里是生效后的两个值。 |
| `AI INTERVAL <ms>` | `OK AI INTERVAL <ms>` | 两次推理的最小间隔，0–5000。越界返回 `ERR INTERVAL_RANGE`。 |
| `AI SUB [port]` | `OK AI SUB <ip>:<port>` | 把来源 IP 的 `port`（缺省 8557）设为 AI 结果订阅者。只有一个订阅者，后设的覆盖先设的。 |
| `AI UNSUB` | `OK AI UNSUB` | 取消订阅。 |
| `MODE <stream\|ai\|eco>` | `OK MODE <mode>` | `stream`：关推理；`ai`：开推理，间隔 33 ms；`eco`：开推理，间隔 200 ms。其它取值不改变状态，应答里是当前模式。缺参数返回 `ERR MODE_ARG`。 |

其它 `AI ...` 子命令返回 `ERR AI_CMD`。

当前 SG2002 平台的模型：`yolo11n` `yolo26n` `yolov8n` `yolov5s` `seg` `pose` `hand` `face`
`emotion` `obb` `ocr` `qrcode` `marine` `clip`（定义在 `platforms/sg2002/models.cpp`）。

### 2.3 CLIP 开放词表

`clip` 模型把画面与一组文字提示词比对。提示词库是设备上的 `clip_prompts.bin`
（由 `tools/encode_clip_prompts.py` 生成）。

| 命令 | 应答 | 说明 |
|---|---|---|
| `CLIP LIST` | `{"count":<n>,"total":<m>,"filter":"<f>","prompts":["...",...]}` | `total` 是词库总数，`count` 和 `prompts` 是当前筛选后生效的提示词。 |
| `CLIP FILTER [text]` | `OK CLIP FILTER <text>` | 筛选提示词。空或 `all`：全部；`underwater` / `daily`：按类别；其它：对类别和标签做不区分大小写的子串匹配。 |
| `CLIP RELOAD` | `OK CLIP RELOAD count=<n>` | 重新读取词库文件。失败返回 `ERR CLIP_RELOAD`。 |
| `CLIP SET <id> <label64> <scale> <q64>` | `OK CLIP SET <id>` | 新增或替换同 ID 的自定义词。`id` 为 1 至 2147483647，`label64` 为 Base64 编码的 UTF-8 名称（保留最多 95 字节），`q64` 为 Base64 编码的有符号 int8 向量，解码后长度等于 `dim`。每个分量乘以 `scale` 后做 L2 归一化。维数错误返回 `ERR CLIP_DIM`，无法写入时返回 `ERR CLIP_SET`，例如词表已满而 ID 不存在。 |
| `CLIP DEL <id>` / `CLIP CLEAR` | `OK CLIP DEL <id>` / `OK CLIP CLEAR` | 移除指定词或清空自定义词表。 |
| `CLIP SRC user` / `CLIP SRC bank` | `OK CLIP SRC <src>` | 选择自定义词表或设备词库。`CLIP FILTER` 仅影响设备词库。 |
| `CLIP THRESH <cosine>` | `OK CLIP THRESH <cosine>` | 设置余弦相似度门限，范围 0.05 至 0.50。 |
| `CLIP MAP 0` / `CLIP MAP 1` | `OK CLIP MAP <n>` | 控制检测结果是否附带热区网格。 |
| `CLIP INFO` | JSON | `src`、`thresh`、`map` 为当前设置，`grid` 为 `[列数,行数]`，`dim` 为词向量维数，`ids` 为自定义词的 ID 列表，`max_user` 为容量。`bank`、`bank_active`、`filter` 对应内置词库；`rev` 为本次进程启动后的自定义配置修订号。 |

`SET`、`FILTER` 和 `RELOAD` 等待推理线程处理后应答。`DEL`、`CLEAR`、`SRC`、`THRESH` 和 `MAP`
在排队后应答。`INFO` 在此前排队的命令处理完成后返回状态。等待超过约 2 秒返回
`ERR CLIP_BUSY`，已排队的操作仍可能完成。未知子命令返回 `ERR CLIP_CMD`。
`grid` 为 `[0,0]` 表示当前没有可用的 CLIP 网格；`[1,1]` 表示模型只提供整图分数。

### 2.4 画质

| 命令 | 应答 | 说明 |
|---|---|---|
| `ISP <wb_k> <ev_x10> <shutter_us> <iso_max>` | `OK ISP <wb_k> <ev_x10> <shutter_us> <iso_max>` | 四个整数：白平衡色温（K，1500–12000，范围外为自动）、曝光补偿（0.1 EV 为单位，±30）、最长快门（微秒）、最高 ISO。参数个数不对返回 `ERR ISP_ARGS`。 |
| `ENHANCE <aqua> <dehaze> <dnr> <eis> <horizon>` | `OK ENHANCE <a> <d> <n> <e> <h>` | 五个 0/1 开关：水下色彩、去雾、暗光降噪、防抖、地平线校正。`eis` 和 `horizon` 目前只记录，固件未实现。参数个数不对返回 `ERR ENHANCE_ARGS`。 |
| `ISP PRESET <name>` | `OK ISP PRESET <name>` | `aqua` / `dehaze` / `night` 分别**打开**对应开关（可叠加）；其它任何取值关闭全部并回到 `normal`。缺参数返回 `ERR ISP_ARG`。 |
| `PRESET <name>` | `OK PRESET <name>` | 视角预设名（缺省 `WIDE`）。目前只记录，不改变画面。 |

### 2.5 状态与数据

| 命令 | 应答 |
|---|---|
| `STATUS` 或 `GET_CONFIG` | `{"streaming":0\|1,"fps":<f>,"bitrate":<kbps>,"gop":<n>,"ai_enabled":0\|1,"model":"<name>","conf":<f>,"nms":<f>,"infer_ms":<f>,"ai_fps":<f>,"mode":"<mode>","isp_preset":"<name>","highlights":<n>}` |
| `HIGHLIGHTS` | `{"count":<n>,"items":[{"ts":<ms>,"label":"<s>","score":<f>},...]}` |
| `HIGHLIGHT_CLEAR` | `OK HIGHLIGHTS CLEARED` |
| `TELEM` | `OK depth=0.0 temp=26.5 max_depth=0.0 dive_sec=0 vz=0.0`（占位数据，深度/温度传感器尚未接入） |

- `streaming` 指 UDP 推流是否进行中；`fps` 是最近 2 秒的实际编码帧率；`bitrate` 是设定值。
- 精彩时刻（highlight）：置信度 ≥ 0.55 的检测结果，同一标签 10 秒内只记一次，最多保留
  64 条。`ts` 是设备开机后的毫秒数。

## 3. 视频流格式

HTTP 和 UDP 两路内容相同：MPEG-TS，内含一路 H.264（Annex-B，无音频）。

| 项 | 值 |
|---|---|
| PAT | PID 0x0000 |
| PMT | PID 0x1000 |
| 视频 | PID 0x0100，stream_type 0x1B，PCR 也在该 PID |
| PAT + PMT | 每个关键帧前各发一次 |
| 时间戳 | 90 kHz。PTS = 采集时间 + 18000（比 PCR 超前 200 ms，避免播放器判定迟到丢帧） |
| 访问单元 | 每帧一个 PES，帧尾附带一个 AUD（`00 00 00 01 09 F0`） |

- **UDP**：每个包是整数个 TS 包，最多 7 个（1316 字节），不会被 IP 分片。新接入时从关键帧开始。
- **HTTP**：任意请求路径都返回 `200`，`Content-Type: video/mp2t`，随后持续输出 TS。最多 4
  个客户端同时连接。客户端接收过慢时，设备丢弃其积压数据并从下一个关键帧恢复。

## 4. AI 结果格式

每次推理向订阅者发送一个 UDP 包，内容是一行 JSON：

```json
{"ts":123456,"model":"yolo11n","w":1280,"h":720,"infer_ms":41.3,
 "dets":[{"cls":0,"label":"person","score":0.87,"x1":100,"y1":50,"x2":400,"y2":700,
          "kps":[[320,120,0.91],[-1,-1,0.00]]}],
 "seg":{"w":80,"h":45,"rle":[0,1200,1,35,0,2365]}}
```

| 字段 | 说明 |
|---|---|
| `ts` | 设备开机后的毫秒数 |
| `w` `h` | 坐标所在的画面尺寸，即视频流分辨率 |
| `infer_ms` | 本次推理耗时（含二级模型） |
| `dets[]` | 最多 30 个目标。`x1 y1 x2 y2` 是 `w`×`h` 画面内的像素坐标 |
| `dets[].kps` | 可选，`[x, y, score]` 数组。`pose`：17 个人体关键点；`face` / `emotion`：5 个面部关键点；`hand`：21 个手部关键点；`obb`：旋转框的 4 个角点。无效点为 `[-1,-1,0.00]` |
| `seg` | 可选，`seg` 和 `qrcode` 模型才有。`w`×`h` 的网格按行展开后做游程编码：`rle` 是 `[值, 长度, 值, 长度, ...]`，值 0 为背景，其它为 `类别 % 250 + 1` |

各模型的 `label`：

| 模型 | `label` 内容 |
|---|---|
| `yolo11n` `yolo26n` `yolov8n` `yolov5s` `seg` | COCO 80 类名称 |
| `pose` / `face` / `qrcode` | `person` / `face` / `qrcode` |
| `hand` | `手势(左右手)`，如 `PALM(R)`。手势：`OK` `PALM` `PEACE` `POINT` `THUMB_UP` `FIST` `HAND` |
| `emotion` | `angry` `disgust` `fear` `happy` `sad` `surprise` `neutral` |
| `obb` | DOTA 15 类名称 |
| `ocr` | 识别出的文字，最多 5 行 |
| `marine` | ImageNet 类别名，前 3 名（概率 ≥ 0.12）。框固定为画面中央区域 |
| `clip` | 提示词，按 `sim` 从高到低最多 5 条。`cls` 为自定义词 ID 或内置词库索引，`sim` 为最强三个单元格（不足三个时取全部）的平均余弦相似度。`score` 将 `[0.10,0.34]` 线性映射到 `[0,1]`，用于显示强度。 |

支持网格的 CLIP 模型同时返回峰值附近连通区域的像素范围。打开 `CLIP MAP 1` 后，结果附带
`map` 字符串，如 `8x8:<64 个十六进制字符>`。网格从左上角开始按行排列，强度为 0 至 15，
分别对应门限下方 0.06 到门限上方 0.10。模型从同一次推理取得分数和区域。整图模型仍返回
`sim` 和 `score`，其坐标为零且省略 `map`。

## 5. 尚未实现

下列内容是多芯片、多产品共用一个 App 所需要的，**目前固件和 App 都还没有**：

- 协议版本号：设备上报版本，App 判断是否兼容。
- 完整的能力上报：支持的分辨率、编码格式、画质开关。现在只有 `AI LIST` 上报模型列表。
