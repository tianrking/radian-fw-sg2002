#!/usr/bin/env python3
"""Black-box check of the OpenDive device protocol (protocol/PROTOCOL.md).

Sends every control command, pulls the UDP and HTTP streams and subscribes to AI results, then
writes a report. Everything that depends on the live scene or on timing is reduced to a
pass/fail check or a placeholder, so the reports of two firmware builds (or of two chips) can
be compared with a plain diff.

    python3 proto_check.py report.txt

Environment:  OD_HOST (default 127.0.0.1)  OD_CTRL (8556)  OD_HTTP (8554)

Run it on the device itself, or from a PC that the device can reach on UDP 8555 and 8557.
Only one client can receive the UDP stream and the AI results, so a connected app will disturb
the check: either close the app or start the firmware on private ports and point OD_CTRL /
OD_HTTP at them. The check changes encoder, AI and image settings and puts the defaults back.
"""
import collections
import json
import os
import re
import socket
import sys
import time

HOST = os.environ.get("OD_HOST", "127.0.0.1")
CTRL, TS_PORT, AI_PORT = int(os.environ.get("OD_CTRL", "8556")), 8555, 8557
HTTP = int(os.environ.get("OD_HTTP", "8554"))

out = []
def rep(line):
    out.append(line)
    print(line, flush=True)

ctrl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
ctrl.bind(("0.0.0.0", 0))
ctrl.settimeout(4.0)
ts_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
ts_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
ts_sock.bind(("0.0.0.0", TS_PORT))
ai_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
ai_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)
ai_sock.bind(("0.0.0.0", AI_PORT))

def drain(sock):
    sock.settimeout(0.0)
    try:
        for _ in range(4096):
            sock.recvfrom(65536)
    except (BlockingIOError, socket.timeout):
        pass

def cmd_raw(text):
    drain(ctrl)
    ctrl.settimeout(4.0)
    ctrl.sendto(text.encode(), (HOST, CTRL))
    try:
        data, _ = ctrl.recvfrom(65536)
        return data.decode("utf-8", "replace")
    except socket.timeout:
        return "<NO RESPONSE>"

FLOATY = ("fps", "infer_ms", "ai_fps")
def norm_status(resp):
    try:
        d = json.loads(resp)
    except ValueError:
        return resp
    keys = list(d.keys())
    for k in FLOATY:
        if k in d:
            d[k] = "<f>"
    if "highlights" in d:
        d["highlights"] = "<n>"
    return json.dumps(collections.OrderedDict((k, d[k]) for k in keys), ensure_ascii=False)

def cmd(text, norm=None):
    r = cmd_raw(text)
    shown = norm(r) if norm else r
    rep("CMD %-34r -> %r" % (text, shown))
    return r

# ---------------------------------------------------------------- MPEG-TS analysis
def crc32_mpeg2(data):
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if crc & 0x80000000 else (crc << 1) & 0xFFFFFFFF
    return crc

def section_ok(payload):
    sec = payload[1 + payload[0]:]
    length = ((sec[1] & 0x0F) << 8) | sec[2]
    total = 3 + length
    return crc32_mpeg2(sec[:total - 4]) == int.from_bytes(sec[total - 4:total], "big"), bytes(sec[:total])

def parse_pts(b):
    return ((b[0] >> 1) & 0x07) << 30 | b[1] << 22 | (b[2] >> 1) << 15 | b[3] << 7 | b[4] >> 1

def analyze_ts(buf, label, seconds):
    n = len(buf) // 188
    pids = collections.Counter()
    cc_last, cc_err = {}, 0
    sync_ok = True
    pat = pmt = None
    pat_ok = pmt_ok = True
    pts, leads, key_pes, first_pid = [], collections.Counter(), 0, None
    first_nals = collections.Counter()
    pes_hdr_ok = True
    for i in range(n):
        p = buf[i * 188:(i + 1) * 188]
        if p[0] != 0x47:
            sync_ok = False
            continue
        pid = ((p[1] & 0x1F) << 8) | p[2]
        pusi = bool(p[1] & 0x40)
        afc = (p[3] >> 4) & 3
        cc = p[3] & 0x0F
        if first_pid is None:
            first_pid = pid
        if pid in cc_last and (afc & 1) and ((cc_last[pid] + 1) & 0x0F) != cc:
            cc_err += 1
        cc_last[pid] = cc
        pids[pid] += 1
        off, pcr, rai = 4, None, False
        if afc & 2:
            afl = p[4]
            if afl > 0:
                rai = bool(p[5] & 0x40)
                if p[5] & 0x10:
                    pcr = p[6] << 25 | p[7] << 17 | p[8] << 9 | p[9] << 1 | p[10] >> 7
            off = 5 + afl
        payload = p[off:]
        if pid == 0x0000 and pusi:
            ok, sec = section_ok(payload)
            pat_ok = pat_ok and ok
            pat = sec.hex()
        elif pid == 0x1000 and pusi:
            ok, sec = section_ok(payload)
            pmt_ok = pmt_ok and ok
            pmt = sec.hex()
        elif pid == 0x0100 and pusi:
            if payload[:4] != b"\x00\x00\x01\xe0" or payload[6] != 0x80 or payload[7] != 0x80 or payload[8] != 5:
                pes_hdr_ok = False
                continue
            t = parse_pts(payload[9:14])
            pts.append(t)
            if pcr is not None:
                leads[t - pcr] += 1
            es = payload[14:]
            nal = None
            for j in range(len(es) - 4):
                if es[j] == 0 and es[j + 1] == 0 and (es[j + 2] == 1 or (es[j + 2] == 0 and es[j + 3] == 1)):
                    nal = es[j + (3 if es[j + 2] == 1 else 4)] & 0x1F
                    break
            first_nals[nal] += 1
            if rai:
                key_pes += 1
    deltas = collections.Counter((b - a) for a, b in zip(pts, pts[1:]))
    fps = len(pts) / seconds if seconds > 0 else 0
    rep("TS %s: aligned=%s sync_ok=%s first_pid=0x%04x pids=%s" % (
        label, len(buf) % 188 == 0, sync_ok, first_pid if first_pid is not None else 0xFFFF,
        sorted("0x%04x" % k for k in pids)))
    rep("TS %s: cc_errors=%d pat_crc_ok=%s pmt_crc_ok=%s pes_header_ok=%s" % (label, cc_err, pat_ok, pmt_ok, pes_hdr_ok))
    rep("TS %s: pat=%s" % (label, pat))
    rep("TS %s: pmt=%s" % (label, pmt))
    rep("TS %s: pts_minus_pcr=%s monotonic=%s frame_delta_near_3000=%s" % (
        label, sorted(leads.keys()), all(b > a for a, b in zip(pts, pts[1:])),
        bool(deltas) and abs(deltas.most_common(1)[0][0] - 3000) <= 2))
    rep("TS %s: first_nal_types=%s keyframes>0=%s pat_per_key=%s fps_25_to_35=%s frames>20=%s" % (
        label, sorted(str(k) for k in first_nals), key_pes > 0,
        pids[0x0000] == key_pes and pids[0x1000] == key_pes, 25 <= fps <= 35, len(pts) > 20))
    return len(pts)

def collect_udp(sock, seconds):
    sock.settimeout(0.5)
    end = time.time() + seconds
    chunks, sizes_ok = [], True
    while time.time() < end:
        try:
            d, _ = sock.recvfrom(65536)
        except socket.timeout:
            continue
        if len(d) % 188 != 0 or len(d) > 1316 or len(d) == 0:
            sizes_ok = False
        chunks.append(d)
    return b"".join(chunks), sizes_ok, len(chunks)

# ---------------------------------------------------------------- 1. control commands
rep("== fresh state")
cmd("STATUS", norm_status)
cmd("GET_CONFIG", norm_status)
cmd("AI LIST")
cmd("CLIP LIST")
cmd("HIGHLIGHTS")
cmd("TELEM")
cmd("PING")

rep("== errors and odd input")
for c in ("GARBAGE", "status", "MODE", "AI", "AI ", "AI BOGUS", "AI MODEL", "AI MODEL nosuch",
          "CLIP", "CLIP BOGUS", "ISP", "ISP 1 2", "ISP PRESET", "ENHANCE 1 0", "BITRATE", "BITRATE 50",
          "BITRATE 99999", "BITRATE abc", "GOP 2", "GOP 500", "AI THRESH 0.99", "AI THRESH x",
          "AI INTERVAL 9999", "AI INTERVAL -1", "STATUS\r\n", "PING   "):
    cmd(c)

rep("== encoder")
cmd("IDR")
cmd("BITRATE 1800")
cmd("GOP 30")
cmd("STATUS", norm_status)
cmd("BITRATE 1500")
cmd("GOP 15")

rep("== ai settings")
cmd("AI THRESH 0.5 0.6")
cmd("AI THRESH 0.3")
cmd("AI THRESH 0.45 0.05")
cmd("AI INTERVAL 100")
cmd("AI SUB 8557")
cmd("AI SUB")
cmd("AI SUB 0")
cmd("AI UNSUB")
cmd("MODE eco")
cmd("STATUS", norm_status)
cmd("MODE ai")
cmd("STATUS", norm_status)
cmd("MODE xyz")
cmd("MODE stream")
cmd("STATUS", norm_status)
cmd("AI THRESH 0.40 0.45")
cmd("AI INTERVAL 40")

rep("== image tuning")
cmd("PRESET LINEAR")
cmd("PRESET")
for c in ("ISP PRESET aqua", "ISP PRESET dehaze", "ISP PRESET night", "ISP PRESET normal", "ISP PRESET whatever",
          "ISP 5000 5 8000 800", "ISP 20000 -99 5 99999", "ISP 0 0 16667 1600",
          "ENHANCE 1 0 0 0 0", "ENHANCE 0 1 0 0 0", "ENHANCE 0 0 1 0 0", "ENHANCE 1 1 1 1 1", "ENHANCE 0 0 0 0 0"):
    cmd(c)
    time.sleep(0.15)
cmd("STATUS", norm_status)

rep("== clip prompts")
for c in ("CLIP FILTER underwater", "CLIP LIST", "CLIP FILTER dog", "CLIP LIST", "CLIP FILTER DAILY", "CLIP LIST",
          "CLIP FILTER nothing-matches-this", "CLIP LIST", "CLIP FILTER", "CLIP LIST", "CLIP RELOAD", "CLIP LIST",
          "CLIP FILTERX"):
    cmd(c)

rep("== highlights")
cmd("HIGHLIGHT_CLEAR")
cmd("HIGHLIGHTS")

# ---------------------------------------------------------------- 2. UDP-TS push
rep("== udp-ts")
drain(ts_sock)
cmd("START 8555")
cmd("PING")
cmd("STATUS", norm_status)
buf, sizes_ok, npk = collect_udp(ts_sock, 4.0)
rep("UDP datagrams: all_sizes_valid=%s got_some=%s" % (sizes_ok, npk > 50))
analyze_ts(buf, "udp", 4.0)
cmd("PING")
cmd("STOP")
cmd("PING")
time.sleep(0.5)
drain(ts_sock)
buf, _, npk = collect_udp(ts_sock, 1.0)
rep("UDP after STOP: silent=%s" % (npk == 0))

rep("== udp-ts heartbeat timeout (no PING for 9.5 s)")
cmd("START")
buf, _, npk = collect_udp(ts_sock, 2.0)
rep("UDP after START (default port): streaming=%s" % (npk > 20))
time.sleep(7.5)
drain(ts_sock)
buf, _, npk = collect_udp(ts_sock, 1.5)
rep("UDP 9.5 s without PING: silent=%s" % (npk == 0))
cmd("PING")
cmd("STATUS", norm_status)
cmd("STOP")

# ---------------------------------------------------------------- 3. HTTP-TS pull
rep("== http-ts")
def http_open():
    s = socket.create_connection((HOST, HTTP), timeout=5)
    s.sendall(b"GET /live.ts HTTP/1.1\r\nHost: x\r\n\r\n")
    return s
def http_read(s, seconds):
    s.settimeout(1.0)
    end = time.time() + seconds
    data = b""
    while time.time() < end:
        try:
            d = s.recv(65536)
        except socket.timeout:
            continue
        if not d:
            break
        data += d
    return data
s = http_open()
data = http_read(s, 4.0)
s.close()
head, _, body = data.partition(b"\r\n\r\n")
rep("HTTP header: %r" % head.decode("ascii", "replace"))
analyze_ts(body[:len(body) // 188 * 188], "http", 4.0)

socks = [http_open() for _ in range(5)]
time.sleep(2.5)
got = []
for s in socks:
    s.settimeout(0.5)
    try:
        d = s.recv(65536)
        got.append("data" if len(d) > 200 else ("closed" if len(d) == 0 else "header-only"))
    except socket.timeout:
        got.append("nothing")
    except OSError:
        got.append("closed")
rep("HTTP 5 simultaneous clients: %s" % sorted(got))
for s in socks:
    s.close()
time.sleep(1.5)
s = http_open()
data = http_read(s, 2.0)
s.close()
rep("HTTP reconnect after closing all: streaming=%s" % (len(data) > 20000))

# ---------------------------------------------------------------- 4. AI results
rep("== ai results")
models = json.loads(cmd_raw("AI LIST"))["models"]
drain(ai_sock)
cmd("AI ON")
cmd("AI INTERVAL 0")
def wait_ai(model, seconds):
    ai_sock.settimeout(0.5)
    end = time.time() + seconds
    while time.time() < end:
        try:
            d, _ = ai_sock.recvfrom(65536)
        except socket.timeout:
            continue
        try:
            j = json.loads(d.decode("utf-8"))
        except ValueError:
            return "BAD JSON"
        if j.get("model") != model:
            continue
        shape_ok = (d.endswith(b"\n") and isinstance(j["ts"], int) and isinstance(j["dets"], list)
                    and all(set(x) - {"kps", "sim", "map"} == {"cls", "label", "score", "x1", "y1", "x2", "y2"} for x in j["dets"]))
        return "keys=%s w=%s h=%s shape_ok=%s" % (sorted(j.keys()), j["w"], j["h"], shape_ok)
    return "NO RESULT"
for m in models:
    r = cmd_raw("AI MODEL " + m)
    rep("AI %-8s %r -> %s" % (m, r, wait_ai(m, 8.0)))
cmd("STATUS", norm_status)
cmd("AI MODEL yolo11n")
rep("AI yolo11n again -> %s" % wait_ai("yolo11n", 8.0))
cmd("AI UNSUB")
time.sleep(0.5)
drain(ai_sock)
ai_sock.settimeout(1.5)
try:
    ai_sock.recvfrom(65536)
    rep("AI after UNSUB: silent=False")
except socket.timeout:
    rep("AI after UNSUB: silent=True")
cmd("AI OFF")
cmd("AI INTERVAL 40")
r = cmd_raw("HIGHLIGHTS")
try:
    j = json.loads(r)
    rep("HIGHLIGHTS shape_ok=%s" % (j["count"] == len(j["items"]) and all(set(x) == {"ts", "label", "score"} for x in j["items"])))
except ValueError:
    rep("HIGHLIGHTS BAD JSON")
cmd("HIGHLIGHT_CLEAR")
cmd("HIGHLIGHTS")
cmd("STATUS", norm_status)

# ---------------------------------------------------------------- 5. open-vocabulary prompts
# The prompts pushed here are random directions, not real text: this section checks the
# bookkeeping and the shape of the results, not what the model recognises.
rep("== open-vocabulary user prompts")
import base64
import random

def norm_info(resp):
    try:
        d = json.loads(resp)
    except ValueError:
        return resp
    d["rev"] = "<n>"
    return json.dumps(d, ensure_ascii=False)

def info():
    try:
        return json.loads(cmd_raw("CLIP INFO"))
    except ValueError:
        return {}

def clip_set_cmd(pid, label, dim, seed):
    rnd = random.Random(seed)
    vec = [rnd.gauss(0.0, 1.0) for _ in range(dim)]
    norm = sum(v * v for v in vec) ** 0.5
    vec = [v / norm for v in vec]
    scale = max(abs(v) for v in vec) / 127.0
    q = bytes((int(round(v / scale)) & 0xFF) for v in vec)
    return "CLIP SET %d %s %.9f %s" % (pid, base64.b64encode(label.encode("utf-8")).decode(), scale, base64.b64encode(q).decode())

first = info()
dim = int(first.get("dim", 512) or 512)
saved = {"src": first.get("src", "bank"), "thresh": first.get("thresh", 0.19), "map": first.get("map", 0)}
cmd("CLIP CLEAR")
cmd("CLIP SRC bank")
cmd("CLIP THRESH 0.19")
cmd("CLIP MAP 0")
cmd("CLIP INFO", norm_info)

for c in ("CLIP SET", "CLIP SET 1", "CLIP SET 0 YQ== 0.001 AAAA", "CLIP SET 7 YQ== 0.001 AAAA", "CLIP SET 7 !!! 0.001 AAAA",
          "CLIP SET 7 YQ== 0 " + base64.b64encode(bytes(dim)).decode(), "CLIP SET 7 YQ== 0.001 " + base64.b64encode(bytes(dim)).decode(),
          "CLIP DEL", "CLIP DEL 0", "CLIP DEL x", "CLIP THRESH", "CLIP THRESH 0.9", "CLIP THRESH 0.01", "CLIP MAP 2", "CLIP MAP",
          "CLIP SRC", "CLIP SRC other", "CLIP INFOX"):
    r = cmd_raw(c)
    rep("CMD %-34r -> %r" % (c[:34], r))

labels = {11: "alpha", 12: "潜水员 diver", 13: "a red double-decker bus", 14: "δ"}
for pid in sorted(labels):
    r = cmd_raw(clip_set_cmd(pid, labels[pid], dim, pid))
    rep("CLIP SET %d -> %r" % (pid, r))
cmd("CLIP INFO", norm_info)
cmd("CLIP SRC user")
cmd("CLIP THRESH 0.05")
cmd("CLIP MAP 1")
cmd("CLIP INFO", norm_info)

def wait_clip(seconds, want):
    """want(j) -> True when the frame we are waiting for has arrived."""
    ai_sock.settimeout(0.5)
    end = time.time() + seconds
    last = None
    while time.time() < end:
        try:
            d, _ = ai_sock.recvfrom(65536)
            j = json.loads(d.decode("utf-8"))
        except (socket.timeout, ValueError):
            continue
        if j.get("model") != "clip":
            continue
        last = j
        if want(j):
            return j
    return last

drain(ai_sock)
cmd("AI MODEL clip")
cmd("AI ON")
cmd("AI INTERVAL 0")
grid = info().get("grid", [0, 0])
cells = grid[0] * grid[1]
rep("CLIP grid reported while the model is loaded: has_cells=%s" % (cells > 1))
map_re = re.compile(r"^%dx%d:[0-9a-f]{%d}$" % (grid[0], grid[1], cells))
j = wait_clip(8.0, lambda j: len(j["dets"]) > 0)
dets = j["dets"] if j else []
rename_id = dets[0]["cls"] if dets else 11
deleted_id = next(pid for pid in labels if pid != rename_id)
rep("CLIP user results at threshold 0.05: some_prompt_reported=%s at_most_5=%s" % (len(dets) > 0, len(dets) <= 5))
result_checks = (
    all(x["cls"] in labels for x in dets),
    all(labels.get(x["cls"]) == x["label"] for x in dets),
    all(isinstance(x.get("sim"), float) and x["sim"] >= 0.05 for x in dets),
    all(a.get("sim", 0) >= b.get("sim", 0) for a, b in zip(dets, dets[1:])),
    all(isinstance(x.get("map"), str) and map_re.fullmatch(x["map"]) for x in dets)
    if cells > 1 else all("map" not in x for x in dets),
    bool(j) and all(0 <= x["x1"] <= x["x2"] < j["w"] and 0 <= x["y1"] <= x["y2"] < j["h"] for x in dets),
)
results_ok = 0 < len(dets) <= 5 and cells > 0 and all(result_checks)
rep("CLIP user results: ids_known=%s labels_match=%s sim_ok=%s sorted=%s map_ok=%s box_ok=%s" % result_checks)

cmd("CLIP MAP 0")
j = wait_clip(4.0, lambda j: len(j["dets"]) > 0 and all("map" not in x for x in j["dets"]))
map_off_ok = bool(j and j["dets"]) and all("map" not in x and "sim" in x for x in j["dets"])
rep("CLIP MAP 0: scores_only=%s" % map_off_ok)
cmd("CLIP THRESH 0.50")
j = wait_clip(4.0, lambda j: len(j["dets"]) == 0)
high_threshold_ok = bool(j) and len(j["dets"]) == 0
rep("CLIP threshold 0.50: nothing_reported=%s" % high_threshold_ok)
cmd("CLIP THRESH 0.05")

cmd("CLIP DEL %d" % deleted_id)
cmd("CLIP DEL 999")
labels[rename_id] = "电线 renamed"
replacement = cmd_raw(clip_set_cmd(rename_id, labels[rename_id], dim, rename_id))
rep("CLIP SET %d (replace) -> %r" % (rename_id, replacement))
cmd("CLIP INFO", norm_info)
j = wait_clip(4.0, lambda j: any(x["cls"] == rename_id and x["label"] == labels[rename_id] for x in j["dets"]))
dets = j["dets"] if j else []
deleted_ok = deleted_id not in info().get("ids", [deleted_id]) and all(x["cls"] != deleted_id for x in dets)
renamed_ok = replacement.strip() == "OK CLIP SET %d" % rename_id and any(
    x["cls"] == rename_id and x["label"] == labels[rename_id] for x in dets)
rep("CLIP after delete and replace: deleted_gone=%s renamed_seen=%s" % (deleted_ok, renamed_ok))

max_user = int(info().get("max_user", 0) or 0)
overflow = [cmd_raw(clip_set_cmd(pid, "fill %d" % pid, dim, pid)).strip()
            for pid in range(100, 100 + max_user + 1)]
ids = info().get("ids", [])
full_ok = max_user > 0 and len(ids) == max_user and overflow[-1] == "ERR CLIP_SET"
rep("CLIP set capped at max_user: %s (max_user=%d)" % (full_ok, max_user))
cmd("CLIP CLEAR")
cmd("CLIP INFO", norm_info)
j = wait_clip(3.0, lambda j: len(j["dets"]) == 0)
empty_ok = bool(j) and len(j["dets"]) == 0
rep("CLIP empty user set: nothing_reported=%s" % empty_ok)

cmd("CLIP SRC bank")
cmd("CLIP THRESH 0.19")
cmd("CLIP INFO", norm_info)
cmd("AI MODEL yolo11n")
cmd("AI OFF")
cmd("AI UNSUB")
cmd("AI INTERVAL 40")
cmd("CLIP SRC " + str(saved["src"]))
cmd("CLIP THRESH %.3f" % float(saved["thresh"]))
cmd("CLIP MAP %d" % int(saved["map"]))
cmd("STATUS", norm_status)
rep("== done")
open(sys.argv[1], "w", encoding="utf-8").write("\n".join(out) + "\n")
sys.exit(0 if all((results_ok, map_off_ok, high_threshold_ok, deleted_ok, renamed_ok, full_ok, empty_ok)) else 1)
