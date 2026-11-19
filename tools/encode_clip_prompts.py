#!/usr/bin/env python3
"""Encode MobileCLIP text prompts from clip_prompts.txt into clip_prompts.bin + clip_text_embeds.npy.

Binary format (little-endian):
  Header (16 bytes):
    4s  magic       = b"CLIP"
    <I  count       = N
    <I  dim         = 512
    <f  logit_scale = clamped exp(model.logit_scale) in [15.0, 50.0]
  Records (N * 2176 bytes when dim == 512):
    32s category      (UTF-8, NUL-terminated & zero-padded)
    96s display_label (UTF-8, NUL-terminated & zero-padded)
    512f embedding    (float32 L2-normalized)
"""

import argparse
import os
import socket
import stat
import struct
import subprocess
import tempfile
from typing import List, Tuple

import numpy as np
import open_clip
import torch

DEFAULT_TEMPLATES = [
    "a photo of {}",
    "a clear photo of {}",
    "a close-up photo of {}",
    "an image of {}",
    "a camera view of {}",
]


def parse_prompts(path: str) -> List[Tuple[str, str, str]]:
    items: List[Tuple[str, str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("|")
            if len(parts) != 3:
                raise ValueError(
                    f"{path}:{lineno}: expected 'category|english_prompt|display_label', got {line!r}"
                )
            cat, prompt, label = (p.strip() for p in parts)
            if not cat or not prompt or not label:
                raise ValueError(f"{path}:{lineno}: empty field in {line!r}")
            items.append((cat, prompt, label))
    if not items:
        raise ValueError(f"No valid prompts parsed from {path}")
    return items


def encode_fixed_utf8(text: str, field_bytes: int) -> bytes:
    max_content = field_bytes - 1
    raw = text.encode("utf-8")
    if len(raw) > max_content:
        raw = raw[:max_content].decode("utf-8", errors="ignore").encode("utf-8")
    return raw.ljust(field_bytes, b"\x00")


def compute_text_embeddings(
    items: List[Tuple[str, str, str]],
    model_name: str,
    pretrained: str,
    logit_scale_override: float | None,
) -> Tuple[np.ndarray, float]:
    model, _, _ = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)

    with torch.no_grad():
        raw_scale = float(model.logit_scale.exp().detach().item())
        logit_scale = (
            float(logit_scale_override)
            if logit_scale_override is not None
            else float(np.clip(raw_scale, 15.0, 50.0))
        )

        acc = None
        for tmpl in DEFAULT_TEMPLATES:
            texts = [tmpl.format(p) for _, p, _ in items]
            tokens = tokenizer(texts)
            feats = model.encode_text(tokens, normalize=True).float()
            acc = feats if acc is None else (acc + feats)

        embeds = acc / float(len(DEFAULT_TEMPLATES))
        embeds = torch.nn.functional.normalize(embeds, dim=-1)
        embeds_np = embeds.cpu().numpy().astype(np.float32)

    return embeds_np, logit_scale


def write_outputs(
    items: List[Tuple[str, str, str]],
    embeds: np.ndarray,
    logit_scale: float,
    out_bin: str,
    out_npy: str,
) -> None:
    count, dim = embeds.shape
    os.makedirs(os.path.dirname(os.path.abspath(out_bin)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_npy)), exist_ok=True)

    np.save(out_npy, embeds)

    rec_fmt = f"<32s96s{dim}f"
    with open(out_bin, "wb") as f:
        f.write(struct.pack("<4sIIf", b"CLIP", count, dim, float(logit_scale)))
        for idx, (cat, _prompt, label) in enumerate(items):
            vec = embeds[idx].tolist()
            f.write(
                struct.pack(
                    rec_fmt,
                    encode_fixed_utf8(cat, 32),
                    encode_fixed_utf8(label, 96),
                    *vec,
                )
            )

    expected_size = 16 + count * (32 + 96 + dim * 4)
    actual_size = os.path.getsize(out_bin)
    if actual_size != expected_size:
        raise RuntimeError(
            f"Size mismatch for {out_bin}: got {actual_size}, expected {expected_size}"
        )


def push_to_board(
    files: List[str],
    host: str,
    user: str,
    password: str,
    remote_dir: str,
    ctrl_port: int,
) -> None:
    with tempfile.NamedTemporaryFile("w", delete=False, prefix="askpass_") as ap:
        ap.write(f"#!/bin/sh\nprintf '%s\\n' '{password}'\n")
        ap_path = ap.name
    try:
        os.chmod(ap_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        env = os.environ.copy()
        env["DISPLAY"] = "1"
        env["SSH_ASKPASS"] = ap_path
        env["SSH_ASKPASS_REQUIRE"] = "force"

        scp_cmd = [
            "setsid",
            "-w",
            "scp",
            "-O",
            "-o",
            "StrictHostKeyChecking=no",
            *files,
            f"{user}@{host}:{remote_dir}/",
        ]
        subprocess.run(scp_cmd, env=env, check=True)
        print(f"Uploaded {len(files)} files to {user}@{host}:{remote_dir}/")
    finally:
        if os.path.exists(ap_path):
            os.remove(ap_path)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(3.0)
    try:
        sock.sendto(b"CLIP RELOAD\n", (host, ctrl_port))
        resp, _ = sock.recvfrom(4096)
        print(f"UDP {host}:{ctrl_port} CLIP RELOAD -> {resp.decode('utf-8', errors='replace').strip()}")
    except socket.timeout:
        print(f"UDP {host}:{ctrl_port} CLIP RELOAD -> timeout (firmware may not be running yet)")
    finally:
        sock.close()


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Encode MobileCLIP text prompts")
    ap.add_argument("--prompts", default=os.path.join(here, "clip_prompts.txt"))
    ap.add_argument("--out-bin", default="/tmp/mobileclip_build/clip_prompts.bin")
    ap.add_argument("--out-npy", default="/tmp/mobileclip_build/clip_text_embeds.npy")
    ap.add_argument("--model", default="MobileCLIP2-S0")
    ap.add_argument("--pretrained", default="dfndr2b")
    ap.add_argument("--logit-scale", type=float, default=None)
    ap.add_argument("--push", action="store_true", help="SCP to SG2002 /root/models/ and send CLIP RELOAD")
    ap.add_argument("--host", default="10.252.187.1")
    ap.add_argument("--user", default="root")
    ap.add_argument("--password", default="root")
    ap.add_argument("--remote-dir", default="/root/models")
    ap.add_argument("--port", type=int, default=8556)
    args = ap.parse_args()

    items = parse_prompts(args.prompts)
    embeds, logit_scale = compute_text_embeddings(
        items, args.model, args.pretrained, args.logit_scale
    )
    write_outputs(items, embeds, logit_scale, args.out_bin, args.out_npy)
    print(
        f"Encoded {len(items)} prompts ({args.model}/{args.pretrained}, dim={embeds.shape[1]}, "
        f"logit_scale={logit_scale:.3f}) -> {args.out_bin} ({os.path.getsize(args.out_bin)} bytes), {args.out_npy}"
    )

    if args.push:
        push_to_board(
            [args.out_bin, args.out_npy, args.prompts],
            args.host,
            args.user,
            args.password,
            args.remote_dir,
            args.port,
        )


if __name__ == "__main__":
    main()
