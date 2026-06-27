"""
Recognizability sweep for the VIDEO metamer.

Question: the joint video metamer (matching the deep jointDecoder layer) looks
like pure noise. Would more iterations / a different step size make it
recognizable? This script answers that empirically and shows the levers that
*actually* matter:

  1. TARGET-LAYER DEPTH. Metamers of deep layers are many-to-one and generically
     look like noise (Feather et al.). Matching a SHALLOW layer (the visual
     frontend output) keeps pixel structure and looks like a face/lips.
  2. TOTAL-VARIATION REGULARISATION. Penalising high-frequency pixel noise
     (Mahendran & Vedaldi feature inversion) denoises the metamer.
  3. ITERATIONS. More iters lower the match distance but do NOT denoise a deep
     layer -> demonstrated with a 20k-iter jointDecoder run.

For each config we optimise the VIDEO pixels only (audio held fixed at the real
clip for fusion layers) to match the chosen layer, then save a frame montage.
A combined comparison figure is written at the end.

Usage:
    cd /home/aimeeyu/mms_project
    python sweep_video_metamer.py                  # default lrw clip, full sweep
    python sweep_video_metamer.py --clip ABOUT_00003 --dataset lrw_eval_150
"""

import sys
import os
from pathlib import Path

_MMS_PY = "/home/aimeeyu/.conda/envs/mms/bin/python"
if Path(_MMS_PY).exists() and Path(sys.executable).resolve() != Path(_MMS_PY).resolve():
    print(f"[bootstrap] re-execing under {_MMS_PY}", flush=True)
    os.execv(_MMS_PY, [_MMS_PY, *sys.argv])

import time
import json
import argparse
import datetime

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).parent
AV_DIR = REPO_ROOT / "model_metamers_pytorch" / "deep_avsr" / "audio_visual"
sys.path.insert(0, str(AV_DIR))

from config import args as _cfg
from models.av_net import AVNet
from models.visual_frontend import VisualFrontend

# reuse the I/O + helpers already written for the joint script
import run_av_joint_metamers as J

AV_WEIGHTS = "/orcd/data/jhm/001/urops/aimee_yu/deep_avsr_weights/DeepAVSR_Weights/audio-visual.pt"
VF_WEIGHTS = "/orcd/data/jhm/001/urops/aimee_yu/deep_avsr_weights/DeepAVSR_Weights/visual_frontend.pt"
DATA_ROOT = Path("/orcd/data/jhm/001/urops/aimee_yu/avsr_eval_subsets")
OUT_ROOT = Path("/orcd/data/jhm/001/urops/aimee_yu/results/avsr_video_metamer_sweep")

_PIX_LO, _PIX_HI = J._PIX_LO, J._PIX_HI

# Layer depth ordering (shallow -> deep)
LAYER_ORDER = ["vf_features", "videoEncoder", "jointConv", "jointDecoder"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="lrw_eval_150")
    p.add_argument("--clip", default="ABOUT_00003")
    p.add_argument("--out-root", default=str(OUT_ROOT))
    p.add_argument("--video-step", type=float, default=5.0)
    # sweep mode selection
    p.add_argument("--robust-sweep", action="store_true",
                   help="Run the robustness sweep (new configs) instead of the baseline sweep")
    # single-config mode (skips the full sweep + figure)
    p.add_argument("--only-layer", default=None, help="Run one config only at this layer")
    p.add_argument("--iters", type=int, default=4000, help="Iters for single-config mode")
    p.add_argument("--tv", type=float, default=0.0, help="TV lambda for single-config mode")
    p.add_argument("--name", default=None, help="Output name for single-config mode")
    return p.parse_args()


def log(msg, logfile):
    line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(logfile, "a") as f:
        f.write(line + "\n")


def total_variation(vid):
    """vid: (T,1,1,H,W) normalised. Spatial + temporal TV (mean abs diffs)."""
    dh = (vid[..., 1:, :] - vid[..., :-1, :]).abs().mean()
    dw = (vid[..., :, 1:] - vid[..., :, :-1]).abs().mean()
    dt = (vid[1:] - vid[:-1]).abs().mean() if vid.shape[0] > 1 else 0.0
    return dh + dw + dt


def random_transform(vid, jitter_px=4, max_angle=10.0, scale_range=(0.9, 1.1)):
    """Random spatial jitter + rotation + scale applied identically to all frames.

    Using the same transform for all T frames maintains temporal consistency, so the
    network cannot exploit per-frame inconsistencies — this is the key that forces
    stable, structured pixel patterns to emerge.

    vid: (T, 1, 1, H, W)  ->  (T, 1, 1, H, W)
    """
    T, C1, C2, H, W = vid.shape
    x = vid.view(T, 1, H, W)                   # (T, 1, H, W) for F operations

    # 1. Spatial jitter: pad then random crop (differentiable — reflects edge pixels)
    if jitter_px > 0:
        x = F.pad(x, [jitter_px] * 4, mode="reflect")
        dy = torch.randint(0, 2 * jitter_px + 1, (1,)).item()
        dx = torch.randint(0, 2 * jitter_px + 1, (1,)).item()
        x = x[:, :, dy:dy + H, dx:dx + W]

    # 2. Rotation + scale via a single affine grid (same matrix broadcast over T)
    angle = (torch.rand(1).item() * 2 - 1) * max_angle * (np.pi / 180)
    scale = scale_range[0] + torch.rand(1).item() * (scale_range[1] - scale_range[0])
    cos_a = float(np.cos(angle)) * scale
    sin_a = float(np.sin(angle)) * scale
    theta = torch.tensor([[cos_a, -sin_a, 0.0],
                          [sin_a,  cos_a, 0.0]], dtype=torch.float32, device=vid.device)
    theta = theta.unsqueeze(0).expand(T, -1, -1)        # (T, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, mode="bilinear", padding_mode="reflection")

    return x.view(T, 1, 1, H, W)


def optimize_video_robust(vp, ref_vid_pix, layer, audioBatch,
                           n_iters, video_step, tv_lambda,
                           use_robust, jitter_px, max_angle, scale_range,
                           init_from_real, logfile, tag):
    """PGD with optional transformation robustness and optional real-frame init."""
    with torch.no_grad():
        A_ref = vp(ref_vid_pix, layer, audioBatch).detach()

    if init_from_real:
        # Blurred real frames as init — gives the optimizer a structured starting point.
        init = ref_vid_pix.view(-1, 1, 112, 112)
        # Box-blur: repeated avg_pool2d (each pass = 5x5 uniform box)
        for _ in range(3):
            init = F.avg_pool2d(init, 5, stride=1, padding=2)
        vid = init.view_as(ref_vid_pix).clone().clamp(_PIX_LO, _PIX_HI)
    else:
        vid = torch.rand_like(ref_vid_pix) * (_PIX_HI - _PIX_LO) + _PIX_LO

    log_every = max(1, n_iters // 5)
    for it in range(n_iters):
        vid = vid.detach().requires_grad_(True)
        inp = random_transform(vid, jitter_px, max_angle, scale_range) if use_robust else vid
        cur = vp(inp, layer, audioBatch)
        match = J.metamer_loss(A_ref, cur)
        loss = match + tv_lambda * total_variation(vid) if tv_lambda > 0 else match
        loss.backward()
        with torch.no_grad():
            g = vid.grad
            gn = g / (g.flatten().norm() + 1e-12)
            vid = (vid - video_step * gn).clamp(_PIX_LO, _PIX_HI)
        if it % log_every == 0:
            log(f"      [{tag}] iter {it:5d} match {match.item():.4f}", logfile)

    with torch.no_grad():
        dist = J.metamer_loss(A_ref, vp(vid, layer, audioBatch)).item()
    return vid.detach(), dist


class VideoPath(torch.nn.Module):
    """Compute activations along the visual pathway at a chosen layer.

    audioBatch (encoded real audio) is precomputed/fixed and supplied for the
    fusion layers so we isolate the video pixels as the only variable.
    """

    def __init__(self, avnet: AVNet, vf: VisualFrontend):
        super().__init__()
        self.net = avnet
        self.vf = vf

    def forward(self, vid_pix, layer, audioBatch=None):
        feats = self.vf(vid_pix)                     # (T_v,1,512)
        if layer == "vf_features":
            return feats
        v = self.net.positionalEncoding(feats)
        venc = self.net.videoEncoder(v)
        if layer == "videoEncoder":
            return venc
        joint = torch.cat([audioBatch, venc], dim=2)
        joint = joint.transpose(0, 1).transpose(1, 2)
        joint = self.net.jointConv(joint)
        joint = joint.transpose(1, 2).transpose(0, 1)
        if layer == "jointConv":
            return joint
        joint = self.net.jointDecoder(joint)
        if layer == "jointDecoder":
            return joint
        raise ValueError(layer)


def encode_audio(avnet, ref_aud):
    x = ref_aud.transpose(0, 1).transpose(1, 2)
    x = avnet.audioConv(x)
    x = x.transpose(1, 2).transpose(0, 1)
    x = avnet.positionalEncoding(x)
    return avnet.audioEncoder(x)


def optimize_video(vp, ref_vid_pix, layer, audioBatch, n_iters, video_step, tv_lambda, logfile, tag):
    with torch.no_grad():
        A_ref = vp(ref_vid_pix, layer, audioBatch).detach()
    vid = torch.rand_like(ref_vid_pix) * (_PIX_HI - _PIX_LO) + _PIX_LO
    log_every = max(1, n_iters // 5)
    for it in range(n_iters):
        vid = vid.detach().requires_grad_(True)
        cur = vp(vid, layer, audioBatch)
        match = J.metamer_loss(A_ref, cur)
        loss = match + tv_lambda * total_variation(vid) if tv_lambda > 0 else match
        loss.backward()
        with torch.no_grad():
            g = vid.grad
            gn = g / (g.flatten().norm() + 1e-12)
            vid = (vid - video_step * gn).clamp(_PIX_LO, _PIX_HI)
        if it % log_every == 0:
            log(f"      [{tag}] iter {it:5d} match {match.item():.4f}", logfile)
    with torch.no_grad():
        dist = J.metamer_loss(A_ref, vp(vid, layer, audioBatch)).item()
    return vid.detach(), dist


def main():
    a = parse_args()
    out_root = Path(a.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    logfile = out_root / "run.log"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log("=" * 70, logfile)
    log(f"VIDEO metamer recognizability sweep | {a.dataset}/{a.clip} | device={device}", logfile)
    log("=" * 70, logfile)

    avnet = AVNet(_cfg["TX_NUM_FEATURES"], _cfg["TX_ATTENTION_HEADS"], _cfg["TX_NUM_LAYERS"],
                  _cfg["PE_MAX_LENGTH"], _cfg["AUDIO_FEATURE_SIZE"], _cfg["TX_FEEDFORWARD_DIM"],
                  _cfg["TX_DROPOUT"], _cfg["NUM_CLASSES"])
    avnet.load_state_dict(torch.load(AV_WEIGHTS, map_location=device))
    avnet.eval().to(device)
    for p in avnet.parameters():
        p.requires_grad_(False)
    vf = VisualFrontend()
    vf.load_state_dict(torch.load(VF_WEIGHTS, map_location=device))
    vf.eval().to(device)
    for p in vf.parameters():
        p.requires_grad_(False)
    vp = VideoPath(avnet, vf)
    log("Models loaded.", logfile)

    ds_dir = Path(DATA_ROOT) / a.dataset
    video_path = ds_dir / "video" / (a.clip + ".mp4")
    wav_path = ds_dir / "audio" / (a.clip + ".wav")

    vid_pix = J.read_roi_frames(video_path)
    audInp = J.read_audio_stft(wav_path)
    audInp, vid_pix, inpLen = J.align(audInp, vid_pix)
    ref_aud = torch.from_numpy(audInp).unsqueeze(1).float().to(device)
    ref_vid_pix = torch.from_numpy(vid_pix).float().to(device)
    audioBatch = encode_audio(avnet, ref_aud).detach()
    real_u8 = J.frames_to_uint8(ref_vid_pix)
    log(f"T_video={inpLen}  T_audio={ref_aud.shape[0]}", logfile)

    # Single-config mode: run one config, save montage/video, skip the figure.
    if a.only_layer is not None:
        name = a.name or f"{a.only_layer}_{a.iters}_tv{a.tv}"
        log(f"--- single: {name} layer={a.only_layer} iters={a.iters} step={a.video_step} tv={a.tv} ---", logfile)
        t0 = time.time()
        vid, dist = optimize_video(vp, ref_vid_pix, a.only_layer, audioBatch, a.iters,
                                   a.video_step, a.tv, logfile, name)
        u8 = J.frames_to_uint8(vid)
        J.save_montage(u8, out_root / f"montage_{name}.png")
        J.save_video_mp4(u8, out_root / f"video_{name}.mp4")
        torch.save(vid.cpu(), out_root / f"video_{name}.pt")
        log(f"    -> dist={dist:.4f} ({time.time()-t0:.0f}s)  saved {name}", logfile)
        return

    if a.robust_sweep:
        # ── Transformation-robustness sweep ──────────────────────────────────
        # Each config: (name, layer, n_iters, vstep, tv, robust, jitter, angle, scale, init_real)
        robust_configs = [
            # Baseline (no robustness) for comparison
            ("vf_base",          "vf_features",  4000, a.video_step, 0.05,  False, 0,  0,    (1, 1),    False),
            # Layer: vf_features — shallow, most promising from baseline sweep
            ("vf_jitter",        "vf_features",  4000, a.video_step, 0.0,   True,  6,  0,    (1, 1),    False),
            ("vf_jitter_TV",     "vf_features",  4000, a.video_step, 0.05,  True,  6,  0,    (1, 1),    False),
            ("vf_full_rob",      "vf_features",  4000, a.video_step, 0.0,   True,  6,  12,   (0.88, 1.12), False),
            ("vf_full_rob_TV",   "vf_features",  4000, a.video_step, 0.05,  True,  6,  12,   (0.88, 1.12), False),
            ("vf_real_init",     "vf_features",  4000, a.video_step, 0.0,   False, 0,  0,    (1, 1),    True),
            ("vf_real_init_rob", "vf_features",  4000, a.video_step, 0.05,  True,  6,  12,   (0.88, 1.12), True),
            # Layer: videoEncoder — one step deeper
            ("venc_full_rob_TV", "videoEncoder", 4000, a.video_step, 0.05,  True,  6,  12,   (0.88, 1.12), False),
            ("venc_real_rob_TV", "videoEncoder", 4000, a.video_step, 0.05,  True,  6,  12,   (0.88, 1.12), True),
            # Layer: jointDecoder — confirm augmentation still cannot rescue deep layer
            ("jd_full_rob_TV",   "jointDecoder", 4000, a.video_step, 0.05,  True,  6,  12,   (0.88, 1.12), False),
        ]

        results = []
        montages = {"REAL": real_u8}
        for (name, layer, n_iters, vstep, tvlam, robust, jitter, angle, scale, init_real) in robust_configs:
            rob_str = f"rob={robust} jitter={jitter} angle={angle} scale={scale} init_real={init_real}"
            log(f"--- {name}: layer={layer} iters={n_iters} tv={tvlam} {rob_str} ---", logfile)
            t0 = time.time()
            vid, dist = optimize_video_robust(
                vp, ref_vid_pix, layer, audioBatch,
                n_iters, vstep, tvlam, robust, jitter, angle, scale, init_real, logfile, name)
            u8 = J.frames_to_uint8(vid)
            montages[name] = u8
            J.save_montage(u8, out_root / f"montage_{name}.png")
            J.save_video_mp4(u8, out_root / f"video_{name}.mp4")
            torch.save(vid.cpu(), out_root / f"video_{name}.pt")
            results.append({"name": name, "layer": layer, "n_iters": n_iters,
                            "tv_lambda": tvlam, "robust": robust,
                            "jitter_px": jitter, "max_angle": angle, "scale_range": list(scale),
                            "init_from_real": init_real,
                            "match_distance": round(dist, 4), "sec": round(time.time() - t0, 1)})
            log(f"    -> dist={dist:.4f} ({time.time()-t0:.0f}s)", logfile)

        (out_root / "robust_sweep_results.json").write_text(json.dumps(results, indent=2))

        # ── Figure ────────────────────────────────────────────────────────────
        dist_by = {r["name"]: r["match_distance"] for r in results}
        order = ["REAL"] + [r["name"] for r in robust_configs]
        n_cols = 10
        fig, axes = plt.subplots(len(order), 1, figsize=(16, 1.6 * len(order)))
        label = {
            "REAL":            "REAL video (input)",
            "vf_base":         "vf_features, no robustness, TV=0.05  (baseline)",
            "vf_jitter":       "vf_features + jitter only",
            "vf_jitter_TV":    "vf_features + jitter + TV",
            "vf_full_rob":     "vf_features + jitter + rot + scale",
            "vf_full_rob_TV":  "vf_features + jitter + rot + scale + TV",
            "vf_real_init":    "vf_features + real-frame init (no robustness)",
            "vf_real_init_rob":"vf_features + real-frame init + full robustness + TV",
            "venc_full_rob_TV":"videoEncoder + full robustness + TV",
            "venc_real_rob_TV":"videoEncoder + real-frame init + full robustness + TV",
            "jd_full_rob_TV":  "jointDecoder + full robustness + TV  (deep — control)",
        }
        for ax, key in zip(axes, order):
            u8 = montages[key]
            T = u8.shape[0]
            idx = np.linspace(0, T - 1, min(n_cols, T)).round().astype(int)
            strip = np.concatenate([u8[i] for i in idx], axis=1)
            ax.imshow(strip, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            d = "" if key == "REAL" else f"   dist={dist_by[key]:.3f}"
            ax.set_title(label.get(key, key) + d, fontsize=10, loc="left")
        fig.suptitle(f"Transformation-robustness sweep — {a.dataset}/{a.clip}\n"
                     "Real-frame init + robustness + shallow layer -> most recognizable",
                     fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig_path = out_root / "robust_sweep.png"
        fig.savefig(fig_path, dpi=130)
        log(f"DONE. figure: {fig_path}", logfile)
        for r in results:
            log(f"  {r['name']:20s} layer={r['layer']:13s} dist={r['match_distance']:.4f}", logfile)
        return

    # ── Utility: generate just the robust sweep figure from saved montages ─────

    # ── Baseline sweep configs ────────────────────────────────────────────────
    # (name, layer, n_iters, video_step, tv_lambda)
    configs = [
        ("jointDecoder_4k",        "jointDecoder", 4000,  a.video_step, 0.0),
        ("jointDecoder_20k",       "jointDecoder", 20000, a.video_step, 0.0),
        ("jointDecoder_4k_TV",     "jointDecoder", 4000,  a.video_step, 0.05),
        ("jointConv_4k",           "jointConv",    4000,  a.video_step, 0.0),
        ("videoEncoder_4k",        "videoEncoder", 4000,  a.video_step, 0.0),
        ("vf_features_4k",         "vf_features",  4000,  a.video_step, 0.0),
        ("vf_features_4k_TV",      "vf_features",  4000,  a.video_step, 0.05),
    ]

    results = []
    montages = {"REAL": real_u8}
    for name, layer, n_iters, vstep, tvlam in configs:
        log(f"--- {name}: layer={layer} iters={n_iters} step={vstep} tv={tvlam} ---", logfile)
        t0 = time.time()
        vid, dist = optimize_video(vp, ref_vid_pix, layer, audioBatch, n_iters, vstep, tvlam, logfile, name)
        u8 = J.frames_to_uint8(vid)
        montages[name] = u8
        J.save_montage(u8, out_root / f"montage_{name}.png")
        J.save_video_mp4(u8, out_root / f"video_{name}.mp4")
        torch.save(vid.cpu(), out_root / f"video_{name}.pt")
        results.append({"name": name, "layer": layer, "n_iters": n_iters,
                        "video_step": vstep, "tv_lambda": tvlam,
                        "match_distance": round(dist, 4), "sec": round(time.time() - t0, 1)})
        log(f"    -> dist={dist:.4f} ({time.time()-t0:.0f}s)", logfile)

    (out_root / "sweep_results.json").write_text(json.dumps(results, indent=2))

    # ── Combined comparison figure ────────────────────────────────────────────
    order = ["REAL"] + [c[0] for c in configs]
    titles = {
        "REAL": "REAL video (input)",
        "jointDecoder_4k": "jointDecoder, 4k iters  (deep, decision layer)",
        "jointDecoder_20k": "jointDecoder, 20k iters  (more iters != recognizable)",
        "jointDecoder_4k_TV": "jointDecoder, 4k + TV  (TV alone can't rescue deep layer)",
        "jointConv_4k": "jointConv, 4k  (fusion layer)",
        "videoEncoder_4k": "videoEncoder, 4k  (mid)",
        "vf_features_4k": "VisualFrontend features, 4k  (shallow)",
        "vf_features_4k_TV": "VisualFrontend features, 4k + TV  (shallow + denoise)",
    }
    dist_by = {r["name"]: r["match_distance"] for r in results}
    n_cols = 10
    fig, axes = plt.subplots(len(order), 1, figsize=(14, 1.5 * len(order)))
    for ax, key in zip(axes, order):
        u8 = montages[key]
        T = u8.shape[0]
        idx = np.linspace(0, T - 1, min(n_cols, T)).round().astype(int)
        strip = np.concatenate([u8[i] for i in idx], axis=1)
        ax.imshow(strip, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        d = "" if key == "REAL" else f"   (match dist = {dist_by[key]:.3f})"
        ax.set_ylabel("")
        ax.set_title(titles.get(key, key) + d, fontsize=10, loc="left")
    fig.suptitle(f"Video metamer recognizability sweep — {a.dataset}/{a.clip}\n"
                 "Deeper target layer -> noisier metamer; shallow layer + TV -> recognizable",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig_path = out_root / "video_metamer_sweep.png"
    fig.savefig(fig_path, dpi=130)
    log(f"DONE. figure: {fig_path}", logfile)
    for r in results:
        log(f"  {r['name']:22s} layer={r['layer']:13s} dist={r['match_distance']:.4f}", logfile)


if __name__ == "__main__":
    main()
