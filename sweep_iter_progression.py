"""
Iteration-progression sweep: show HOW the video metamer evolves from blurred
real-frame init toward matching the model's activations, across layers.

For every (layer, condition) pair we checkpoint the pixel frames at fixed
iteration intervals. A single representative frame is shown at each checkpoint
so the progression is easy to follow at a glance.

Rows: vf_features | videoEncoder | jointDecoder  ×  {no-robustness | robust+TV}
Cols: blurred-init (iter 0), then iter checkpoints up to 4000

Usage:
    cd /home/aimeeyu/mms_project
    python sweep_iter_progression.py
"""

import sys, os
from pathlib import Path

_MMS_PY = "/home/aimeeyu/.conda/envs/mms/bin/python"
if Path(_MMS_PY).exists() and Path(sys.executable).resolve() != Path(_MMS_PY).resolve():
    os.execv(_MMS_PY, [_MMS_PY, *sys.argv])

import datetime, argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

REPO = Path(__file__).parent
sys.path.insert(0, str(REPO / "model_metamers_pytorch" / "deep_avsr" / "audio_visual"))
sys.path.insert(0, str(REPO))

from config import args as _cfg
from models.av_net import AVNet
from models.visual_frontend import VisualFrontend
import run_av_joint_metamers as J
import sweep_video_metamer as S   # reuse VideoPath, encode_audio, etc.

AV_WEIGHTS = "/orcd/data/jhm/001/urops/aimee_yu/deep_avsr_weights/DeepAVSR_Weights/audio-visual.pt"
VF_WEIGHTS = "/orcd/data/jhm/001/urops/aimee_yu/deep_avsr_weights/DeepAVSR_Weights/visual_frontend.pt"
DATA_ROOT  = Path("/orcd/data/jhm/001/urops/aimee_yu/avsr_eval_subsets")
OUT_ROOT   = Path("/orcd/data/jhm/001/urops/aimee_yu/results/avsr_iter_progression")

CHECKPOINTS = [0, 100, 250, 500, 1000, 2000, 4000]   # iter indices to snapshot
# representative frame to show (frame 26-27 = widest open mouth in ABOUT_00003)
SHOW_FRAME = 26

LAYERS = ["vf_features", "videoEncoder", "jointDecoder"]
LAYER_LABELS = {
    "vf_features":  "VisualFrontend\nfeatures (shallow)",
    "videoEncoder": "Video Encoder\n(mid)",
    "jointDecoder": "Joint Decoder\n(deep — decision)",
}


def log(msg):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def blurred_init(ref_vid):
    """3× 5×5 avg_pool box blur, same as in sweep_video_metamer.py."""
    x = ref_vid.view(-1, 1, 112, 112)
    for _ in range(3):
        x = F.avg_pool2d(x, 5, stride=1, padding=2)
    return x.view_as(ref_vid).clamp(S._PIX_LO, S._PIX_HI)


def optimize_with_checkpoints(vp, ref_vid, layer, audioBatch,
                               n_iters, video_step, tv_lambda,
                               use_robust, jitter_px, max_angle, scale_range,
                               checkpoints, show_frame):
    """Run PGD and snapshot the chosen frame at each checkpoint iteration.

    Returns: dict {iter: frame_uint8 (H,W np.uint8)}
    """
    snaps = {}
    vid = blurred_init(ref_vid)

    with torch.no_grad():
        A_ref = vp(ref_vid, layer, audioBatch).detach()

    # snapshot the blurred init (iter 0 equivalent)
    snaps[0] = J.frames_to_uint8(vid)[show_frame]

    check_set = set(checkpoints) - {0}   # 0 already captured above

    for it in range(1, n_iters + 1):
        vid = vid.detach().requires_grad_(True)
        inp = S.random_transform(vid, jitter_px, max_angle, scale_range) if use_robust else vid
        cur = vp(inp, layer, audioBatch)
        match = J.metamer_loss(A_ref, cur)
        loss = match + tv_lambda * S.total_variation(vid) if tv_lambda > 0 else match
        loss.backward()
        with torch.no_grad():
            g = vid.grad
            gn = g / (g.flatten().norm() + 1e-12)
            vid = (vid - video_step * gn).clamp(S._PIX_LO, S._PIX_HI)
        if it in check_set:
            snaps[it] = J.frames_to_uint8(vid)[show_frame]
            log(f"    checkpoint iter {it:4d}  match={match.item():.4f}")

    with torch.no_grad():
        final_dist = J.metamer_loss(A_ref, vp(vid, layer, audioBatch)).item()
    return snaps, final_dist


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    avnet = AVNet(_cfg["TX_NUM_FEATURES"], _cfg["TX_ATTENTION_HEADS"], _cfg["TX_NUM_LAYERS"],
                  _cfg["PE_MAX_LENGTH"], _cfg["AUDIO_FEATURE_SIZE"], _cfg["TX_FEEDFORWARD_DIM"],
                  _cfg["TX_DROPOUT"], _cfg["NUM_CLASSES"])
    avnet.load_state_dict(torch.load(AV_WEIGHTS, map_location=device))
    avnet.eval().to(device)
    for p in avnet.parameters(): p.requires_grad_(False)

    vf = VisualFrontend()
    vf.load_state_dict(torch.load(VF_WEIGHTS, map_location=device))
    vf.eval().to(device)
    for p in vf.parameters(): p.requires_grad_(False)

    vp = S.VideoPath(avnet, vf)

    # Load clip
    dataset, clip = "lrw_eval_150", "ABOUT_00003"
    ds_dir = DATA_ROOT / dataset
    vid_raw = J.read_roi_frames(ds_dir / "video" / (clip + ".mp4"))
    aud_raw = J.read_audio_stft(ds_dir / "audio" / (clip + ".wav"))
    aud_raw, vid_raw, _ = J.align(aud_raw, vid_raw)
    ref_vid = torch.from_numpy(vid_raw).float().to(device)
    ref_aud = torch.from_numpy(aud_raw).unsqueeze(1).float().to(device)
    audioBatch = S.encode_audio(avnet, ref_aud).detach()

    real_u8_all = J.frames_to_uint8(ref_vid)
    real_frame  = real_u8_all[SHOW_FRAME]
    blur_frame  = J.frames_to_uint8(blurred_init(ref_vid))[SHOW_FRAME]
    log(f"Clip loaded. T={ref_vid.shape[0]}  show_frame={SHOW_FRAME}")

    # ── Conditions ────────────────────────────────────────────────────────────
    conditions = [
        # (label, use_robust, jitter, angle, scale, tv)
        ("Real-frame init  (no robustness)", False, 0, 0, (1,1), 0.0),
        ("Real-frame init + robustness + TV", True,  6, 12, (0.88, 1.12), 0.05),
    ]

    # collected[condition_idx][layer] = (snaps_dict, final_dist)
    collected = [{} for _ in conditions]

    for ci, (cond_label, robust, jitter, angle, scale, tv) in enumerate(conditions):
        for layer in LAYERS:
            log(f"--- cond={cond_label!r}  layer={layer} ---")
            snaps, dist = optimize_with_checkpoints(
                vp, ref_vid, layer, audioBatch,
                n_iters=4000, video_step=5.0, tv_lambda=tv,
                use_robust=robust, jitter_px=jitter,
                max_angle=angle, scale_range=scale,
                checkpoints=CHECKPOINTS, show_frame=SHOW_FRAME)
            collected[ci][layer] = (snaps, dist)
            log(f"    -> final dist={dist:.4f}")

    # ── Figure ────────────────────────────────────────────────────────────────
    # Layout: one figure per condition (2 figures), or combine into one tall figure.
    # We make ONE combined figure:
    #   Left half: no-robustness    Right half: robustness+TV
    #   Rows: layers
    #   Cols: checkpoints (blurred-init + iter snapshots)
    # Plus a "REAL target" strip at the very top.

    n_layers = len(LAYERS)
    n_conds  = len(conditions)
    n_cols   = len(CHECKPOINTS)          # one column per checkpoint
    # +1 row for the real target, then n_layers rows per condition, separated by a gap row
    total_rows = 1 + n_conds * (n_layers + 1)  # +1 spacer between conditions

    col_labels = [f"iter {c}" if c > 0 else "blurred\ninit" for c in CHECKPOINTS]

    fig = plt.figure(figsize=(n_cols * 1.7 + 2.2, total_rows * 1.7 + 0.8))
    gs  = gridspec.GridSpec(total_rows, n_cols + 1,   # +1 for row labels
                            figure=fig, hspace=0.06, wspace=0.04,
                            left=0.22, right=0.99, top=0.95, bottom=0.02)

    def plot_row(row_idx, frames_by_ckpt, row_label, real=False):
        """frames_by_ckpt: dict {iter: uint8 HxW} or None (real target row)."""
        for ci2, ck in enumerate(CHECKPOINTS):
            ax = fig.add_subplot(gs[row_idx, ci2])
            frame = real_frame if real else frames_by_ckpt.get(ck, np.zeros((112,112), np.uint8))
            ax.imshow(frame, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if row_idx == 0 and ci2 == 0:
                ax.set_title("")
            if row_idx == 0:
                ax.set_title(col_labels[ci2], fontsize=8, pad=3)
        # row label on left-most col
        ax_lbl = fig.add_subplot(gs[row_idx, n_cols])
        ax_lbl.axis("off")
        ax_lbl.text(0, 0.5, row_label, fontsize=8, ha="left", va="center",
                    transform=ax_lbl.transAxes, wrap=True)

    # Top row: real target
    plot_row(0, None, "REAL video\n(activation\ntarget)", real=True)
    # add "REAL (target)" as all-same columns to make it obvious
    for ci2 in range(n_cols):
        ax = fig.add_subplot(gs[0, ci2])
        ax.imshow(real_frame, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        if ci2 == 0:
            ax.set_title(col_labels[0], fontsize=8, pad=3)
        else:
            ax.set_title(col_labels[ci2], fontsize=8, pad=3)
    ax_lbl = fig.add_subplot(gs[0, n_cols])
    ax_lbl.axis("off")
    ax_lbl.text(0, 0.5, "REAL video\n(activation\ntarget)\n← same frame\n  all cols",
                fontsize=8, ha="left", va="center", transform=ax_lbl.transAxes)

    row_cursor = 1
    for ci, (cond_label, *_) in enumerate(conditions):
        # spacer row with condition heading
        for ci2 in range(n_cols + 1):
            ax = fig.add_subplot(gs[row_cursor, ci2])
            ax.axis("off")
            if ci2 == 0:
                ax.text(0, 0.5, f"── {cond_label} ──",
                        fontsize=9, fontweight="bold", ha="left", va="center",
                        transform=ax.transAxes, color="#333")
        row_cursor += 1

        for layer in LAYERS:
            snaps, dist = collected[ci][layer]
            row_lbl = f"{LAYER_LABELS[layer]}\ndist={dist:.3f}"
            for ci2, ck in enumerate(CHECKPOINTS):
                ax = fig.add_subplot(gs[row_cursor, ci2])
                frame = snaps.get(ck, np.zeros((112,112), np.uint8))
                ax.imshow(frame, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
            ax_lbl = fig.add_subplot(gs[row_cursor, n_cols])
            ax_lbl.axis("off")
            ax_lbl.text(0, 0.5, row_lbl, fontsize=8, ha="left", va="center",
                        transform=ax_lbl.transAxes)
            row_cursor += 1

    fig.suptitle(
        f"Iteration progression: blurred real-frame init → metamer, by layer\n"
        f"Clip: {dataset}/{clip}   Frame shown: t={SHOW_FRAME} (peak mouth-open)\n"
        f"Columns = optimizer iteration;  Rows = target layer × condition",
        fontsize=11, y=0.98)

    fig_path = OUT_ROOT / "iter_progression.png"
    fig.savefig(fig_path, dpi=150)
    log(f"DONE.  figure: {fig_path}")

    # Also save one strip per condition+layer showing ALL frames at final iter
    for ci, (cond_label, *_) in enumerate(conditions):
        for layer in LAYERS:
            snaps, dist = collected[ci][layer]
            final_frame = snaps[CHECKPOINTS[-1]]
            # rebuild full-clip montage at final iter: need to re-run... skip, we only stored SHOW_FRAME
            # save the single chosen frame at each checkpoint as a row instead
            strip_imgs = [snaps.get(c, np.zeros((112,112), np.uint8)) for c in CHECKPOINTS]
            strip = np.concatenate(strip_imgs, axis=1)
            import cv2 as cv
            tag = f"{'norob' if not conditions[ci][1] else 'rob'}_{layer}"
            cv.imwrite(str(OUT_ROOT / f"strip_{tag}.png"), strip)

    log("strips saved.")


if __name__ == "__main__":
    main()
