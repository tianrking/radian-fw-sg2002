#!/usr/bin/env python3
"""Export the Apple MobileCLIP2-S0 image encoder and compile it to a Sophgo cv181x .cvimodel.

Two heads are supported:

  cells  (default)  output (1,512,8,8): one embedding per cell of the 8x8 feature grid. The
                    classifier's linear layer is applied as a 1x1 convolution, so the mean of
                    the 64 cells is exactly the usual global image embedding. The firmware uses
                    the cells to tell *where* in the frame a text prompt matches.
  global            output (1,512): the usual pooled embedding only (no position).

Pipeline:
  1. Load MobileCLIP2-S0 (pretrained='dfndr2b', image_mean=(0,0,0), image_std=(1,1,1))
     via open_clip, call eval(), reparameterize_model(), and set GELU(approximate='tanh')
     so cv181x lowers cleanly without unsupported top.Erf.
  2. Export static ONNX (1,3,256,256) to <work-dir>/mobileclip_s0_img.onnx.
  3. Compile with ~/.venvs/tpu-mlir-py310 (model_transform.py + model_deploy.py --chip cv181x).
     BF16 is the default: INT8 loses too much accuracy on this model (cosine < 0.88 against
     the float model). --quantize int8 / auto still build the INT8 trial.
  4. The result is named after what it really is: mobileclip_s0_<head>_<bf16|int8>.cvimodel.
"""

import argparse
import glob
import os
import shutil
import stat
import subprocess
import tempfile

import cv2
import numpy as np
import onnxruntime as ort
import open_clip
import timm
import torch
from PIL import Image


class VisualEncoderWrapper(torch.nn.Module):
    def __init__(self, clip_model: torch.nn.Module) -> None:
        super().__init__()
        self.visual = clip_model.visual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.visual(x)


class VisualCellsWrapper(torch.nn.Module):
    """Image trunk + the classifier's Linear(1024->512) applied per cell as a 1x1 convolution."""

    def __init__(self, clip_model: torch.nn.Module) -> None:
        super().__init__()
        self.trunk = clip_model.visual.trunk
        fc = self.trunk.head.fc
        self.proj = torch.nn.Conv2d(fc.in_features, fc.out_features, kernel_size=1, bias=True)
        with torch.no_grad():
            self.proj.weight.copy_(fc.weight[:, :, None, None])
            self.proj.bias.copy_(fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.trunk.forward_features(x))


def squash_rgb_256(img_path: str) -> np.ndarray:
    """Whole frame stretched to 256x256, which is how the firmware feeds the cells model."""
    img = np.array(Image.open(img_path).convert("RGB"))
    return cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)


def letterbox_rgb_256(img_path: str) -> np.ndarray:
    img = np.array(Image.open(img_path).convert("RGB"))
    h, w = img.shape[:2]
    scale = min(256.0 / float(w), 256.0 / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    px = (256 - nw) // 2
    py = (256 - nh) // 2
    canvas = np.zeros((256, 256, 3), dtype=np.uint8)
    canvas[py : py + nh, px : px + nw] = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_LINEAR
    )
    return canvas


def build_calibration_dataset(
    cali_dir: str, test_frame: str, test_video: str
) -> int:
    os.makedirs(cali_dir, exist_ok=True)
    for fn in os.listdir(cali_dir):
        if fn.endswith((".jpg", ".png")):
            os.remove(os.path.join(cali_dir, fn))

    tf_img = cv2.imread(test_frame)
    if tf_img is None:
        raise FileNotFoundError(f"Missing test frame: {test_frame}")
    cv2.imwrite(os.path.join(cali_dir, "00_test_frame.jpg"), cv2.resize(tf_img, (256, 256)))
    saved = 1

    if os.path.exists(test_video):
        cap = cv2.VideoCapture(test_video)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for idx in np.linspace(0, max(0, total - 1), 18, dtype=int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok and frame is not None:
                cv2.imwrite(
                    os.path.join(cali_dir, f"{saved:02d}_vid_{int(idx):03d}.jpg"),
                    cv2.resize(frame, (256, 256)),
                )
                saved += 1
        cap.release()

    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32) / 255.0
    for k in range(10):
        if k % 3 == 0:
            r = 20 + 60 * np.sin(xx * 8 + k) ** 2
            g = 90 + 110 * (1 - yy) + 30 * np.cos(yy * 12 + k)
            b = 140 + 100 * (1 - yy) + 20 * np.sin((xx + yy) * 10)
        elif k % 3 == 1:
            r = 140 + 80 * xx
            g = 110 + 70 * yy
            b = 70 + 60 * (1 - xx)
            r[60:180, 70:190] = rng.integers(40, 240)
            g[60:180, 70:190] = rng.integers(40, 240)
            b[60:180, 70:190] = rng.integers(40, 240)
        else:
            r = 128 + 100 * np.sin(xx * (k + 3) * np.pi) * np.cos(yy * 5)
            g = 128 + 100 * np.cos(yy * (k + 2) * np.pi)
            b = 128 + 100 * np.sin((xx - yy) * (k + 4) * np.pi)
        noise = rng.normal(0, 12, (256, 256))
        bgr = np.stack(
            [np.clip(b + noise, 0, 255), np.clip(g + noise, 0, 255), np.clip(r + noise, 0, 255)],
            axis=-1,
        ).astype(np.uint8)
        cv2.imwrite(os.path.join(cali_dir, f"{saved:02d}_syn_{k:02d}.jpg"), bgr)
        saved += 1
    return saved


def export_onnx(
    model_name: str,
    pretrained: str,
    onnx_path: str,
    test_lb_png: str,
    test_frame: str,
    head: str,
) -> np.ndarray:
    available = dict((m, t) for m, t in open_clip.list_pretrained())
    if model_name not in available:
        raise ValueError(f"{model_name} not in open_clip.list_pretrained()")

    model, _, _ = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, image_mean=(0, 0, 0), image_std=(1, 1, 1)
    )
    model.eval()
    model = timm.utils.reparameterize_model(model)

    for mod in model.visual.modules():
        if isinstance(mod, torch.nn.GELU):
            mod.approximate = "tanh"

    if head == "cells":
        wrapper = VisualCellsWrapper(model).eval()
        canvas = squash_rgb_256(test_frame)
    else:
        wrapper = VisualEncoderWrapper(model).eval()
        canvas = letterbox_rgb_256(test_frame)
    cv2.imwrite(test_lb_png, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

    x_np = canvas.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0
    with torch.no_grad():
        pt_out = wrapper(torch.from_numpy(x_np)).numpy()

    want = (1, 512, 8, 8) if head == "cells" else (1, 512)
    if pt_out.shape != want:
        raise RuntimeError(f"Expected output shape {want}, got {pt_out.shape}")
    if head == "cells":
        with torch.no_grad():
            ref = model.visual(torch.from_numpy(x_np)).numpy().reshape(-1)
        diff = float(np.max(np.abs(pt_out[0].mean(axis=(1, 2)) - ref)))
        print(f"cells head: max |mean(cells) - global embedding| = {diff:.2e}")
        if diff > 1e-4:
            raise RuntimeError("mean of the cell embeddings does not match the global embedding")

    torch.onnx.export(
        wrapper,
        torch.from_numpy(x_np),
        onnx_path,
        input_names=["image"],
        output_names=["cells" if head == "cells" else "embedding"],
        opset_version=14,
        do_constant_folding=True,
        dynamo=False,
    )

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {"image": x_np})[0].reshape(-1)
    cos_pt = float(
        np.dot(pt_out.reshape(-1), onnx_out)
        / (np.linalg.norm(pt_out.reshape(-1)) * np.linalg.norm(onnx_out))
    )
    print(f"ONNX exported: {onnx_path} ({os.path.getsize(onnx_path)} bytes), cos(PT,ONNX)={cos_pt:.6f}")
    return onnx_out


def run_mlir_cmd(tpu_venv: str, cmd: list[str], cwd: str) -> None:
    env = os.environ.copy()
    env["PATH"] = os.path.join(tpu_venv, "bin") + os.pathsep + env.get("PATH", "")
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def eval_cvimodel_cosine(
    tpu_venv: str, work_dir: str, cvimodel_path: str, onnx_out: np.ndarray
) -> float:
    py = os.path.join(tpu_venv, "bin", "python")
    runner = os.path.join(tpu_venv, "bin", "model_runner.py")
    in_npz = os.path.join(work_dir, "mobileclip_s0_in_f32.npz")
    sim_out = os.path.join(work_dir, "sim_model_out.npz")
    run_mlir_cmd(
        tpu_venv,
        [py, runner, "--input", in_npz, "--model", cvimodel_path, "--output", sim_out],
        work_dir,
    )
    data = np.load(sim_out)
    # The simulator may dump more than the final output; take the tensor of the output's size.
    names = [k for k in data.keys() if data[k].size == onnx_out.size]
    if not names:
        raise RuntimeError(f"no tensor of {onnx_out.size} elements in {sim_out}: "
                           f"{[(k, data[k].shape) for k in data.keys()]}")
    vec = data[names[-1]].astype(np.float32).reshape(-1)
    return float(
        np.dot(onnx_out, vec) / (np.linalg.norm(onnx_out) * np.linalg.norm(vec))
    )


def compile_cvimodel(
    tpu_venv: str,
    work_dir: str,
    onnx_path: str,
    test_lb_png: str,
    cali_dir: str,
    num_cali: int,
    out_cvimodel: str,
    quant_mode: str,
    onnx_out: np.ndarray,
) -> tuple[str, float]:
    py = os.path.join(tpu_venv, "bin", "python")
    t_bin = os.path.join(tpu_venv, "bin")
    mlir_path = os.path.join(work_dir, "mobileclip_s0.mlir")
    top_npz = os.path.join(work_dir, "top_outputs.npz")

    run_mlir_cmd(
        tpu_venv,
        [
            py,
            os.path.join(t_bin, "model_transform.py"),
            "--model_name", "mobileclip_s0",
            "--model_def", onnx_path,
            "--input_shapes", "[[1,3,256,256]]",
            "--mean", "0.0,0.0,0.0",
            "--scale", "0.00392156862745098,0.00392156862745098,0.00392156862745098",
            "--pixel_format", "rgb",
            "--test_input", test_lb_png,
            "--test_result", top_npz,
            "--mlir", mlir_path,
        ],
        work_dir,
    )

    in_npz = os.path.join(work_dir, "mobileclip_s0_in_f32.npz")
    chosen_mode = quant_mode.upper()
    cos_val = 0.0

    if chosen_mode in ("AUTO", "INT8"):
        cali_table = os.path.join(work_dir, "cali_table")
        run_mlir_cmd(
            tpu_venv,
            [
                py,
                os.path.join(t_bin, "run_calibration.py"),
                mlir_path,
                "--dataset", cali_dir,
                "--input_num", str(num_cali),
                "--cali_method", "kl",
                "--search", "False",
                "-o", cali_table,
            ],
            work_dir,
        )
        int8_tmp = os.path.join(work_dir, "_trial_int8.cvimodel")
        run_mlir_cmd(
            tpu_venv,
            [
                py,
                os.path.join(t_bin, "model_deploy.py"),
                "--mlir", mlir_path,
                "--quantize", "INT8",
                "--calibration_table", cali_table,
                "--chip", "cv181x",
                "--test_input", in_npz,
                "--test_reference", top_npz,
                "--tolerance", "0.0,0.0",
                "--skip_validation",
                "--model", int8_tmp,
            ],
            work_dir,
        )
        cos_val = eval_cvimodel_cosine(tpu_venv, work_dir, int8_tmp, onnx_out)
        print(f"INT8 trial cosine vs ONNX FP32: {cos_val:.6f}")
        if cos_val >= 0.88 or chosen_mode == "INT8":
            shutil.move(int8_tmp, out_cvimodel)
            return "INT8", cos_val
        print("INT8 cosine < 0.88; building BF16 cvimodel...")
        chosen_mode = "BF16"

    run_mlir_cmd(
        tpu_venv,
        [
            py,
            os.path.join(t_bin, "model_deploy.py"),
            "--mlir", mlir_path,
            "--quantize", "BF16",
            "--chip", "cv181x",
            "--test_input", in_npz,
            "--test_reference", top_npz,
            "--tolerance", "0.95,0.85",
            "--model", out_cvimodel,
        ],
        work_dir,
    )
    cos_val = eval_cvimodel_cosine(tpu_venv, work_dir, out_cvimodel, onnx_out)
    print(f"BF16 cvimodel cosine vs ONNX FP32: {cos_val:.6f}")
    return chosen_mode, cos_val


def push_model(cvimodel_path: str, host: str, user: str, password: str, remote_dir: str) -> None:
    with tempfile.NamedTemporaryFile("w", delete=False, prefix="askpass_") as ap:
        ap.write(f"#!/bin/sh\nprintf '%s\\n' '{password}'\n")
        ap_path = ap.name
    try:
        os.chmod(ap_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        env = os.environ.copy()
        env["DISPLAY"] = "1"
        env["SSH_ASKPASS"] = ap_path
        env["SSH_ASKPASS_REQUIRE"] = "force"
        subprocess.run(
            [
                "setsid", "-w", "scp", "-O", "-o", "StrictHostKeyChecking=no",
                cvimodel_path, f"{user}@{host}:{remote_dir}/",
            ],
            env=env,
            check=True,
        )
        print(f"Uploaded {cvimodel_path} to {user}@{host}:{remote_dir}/")
    finally:
        if os.path.exists(ap_path):
            os.remove(ap_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build MobileCLIP2-S0 cvimodel for cv181x")
    ap.add_argument("--work-dir", default="/tmp/mobileclip_build")
    ap.add_argument("--tpu-venv", default=os.path.expanduser("~/.venvs/tpu-mlir-py310"))
    ap.add_argument("--test-frame", default="/mnt/f/a0_Licheenano/test_frame.jpg")
    ap.add_argument("--test-video", default="/mnt/f/a0_Licheenano/test_video.mp4")
    ap.add_argument("--model", default="MobileCLIP2-S0")
    ap.add_argument("--pretrained", default="dfndr2b")
    ap.add_argument("--head", choices=["cells", "global"], default="cells")
    ap.add_argument("--quantize", choices=["auto", "int8", "bf16"], default="bf16")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--host", default="10.252.187.1")
    ap.add_argument("--user", default="root")
    ap.add_argument("--password", default="root")
    ap.add_argument("--remote-dir", default="/root/models")
    args = ap.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    cali_dir = os.path.join(args.work_dir, "cali_imgs")
    onnx_path = os.path.join(args.work_dir, "mobileclip_s0_img.onnx")
    test_lb_png = os.path.join(args.work_dir, "test_lb.png")
    out_cvimodel = os.path.join(args.work_dir, "mobileclip_s0_build.cvimodel")

    num_cali = build_calibration_dataset(cali_dir, args.test_frame, args.test_video)
    print(f"Calibration images: {num_cali} in {cali_dir}")
    onnx_out = export_onnx(args.model, args.pretrained, onnx_path, test_lb_png, args.test_frame, args.head)
    mode, cos_val = compile_cvimodel(
        args.tpu_venv,
        args.work_dir,
        onnx_path,
        test_lb_png,
        cali_dir,
        num_cali,
        out_cvimodel,
        args.quantize,
        onnx_out,
    )
    final_name = os.path.join(args.work_dir, f"mobileclip_s0_{args.head}_{mode.lower()}.cvimodel")
    shutil.move(out_cvimodel, final_name)
    out_cvimodel = final_name
    print(
        f"FINAL cvimodel ({args.model}/{args.pretrained}, head={args.head}, quant={mode}): "
        f"{out_cvimodel} ({os.path.getsize(out_cvimodel)} bytes), cos={cos_val:.6f}"
    )

    if args.push:
        push_model(out_cvimodel, args.host, args.user, args.password, args.remote_dir)


if __name__ == "__main__":
    main()
