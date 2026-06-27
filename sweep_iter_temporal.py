"""
sweep_iter_temporal.py
======================
Two outputs:

A) iter_temporal.png
   ─────────────────
   Rows = (condition × layer × iter-checkpoint)
   Cols = evenly-spaced time frames (lip movement)
   Lets you see BOTH how the optimization progresses AND the lip movement
   at each stage — organized like video_metamer_sweep.png but with
   multiple optimization snapshots per configuration.

B) best_sidebyside.mp4  (+ best_sidebyside_static.png)
   ──────────────────────────────────────────────────
   Side-by-side presentation video of the real clip vs the best
   metamer (vf_real_init, dist=0.055).

Usage:
    cd /home/aimeeyu/mms_project
    python sweep_iter_temporal.py
"""

import sys, os
from pathlib import Path

_MMS_PY = "/home/aimeeyu/.conda/envs/mms/bin/python"
if Path(_MMS_PY).exists() and Path(sys.executable).resolve() != Path(_MMS_PY).resolve():
    os.execv(_MMS_PY, [_MMS_PY, *sys.argv])

import datetime, numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cv2 as cv

REPO = Path(__file__).parent
sys.path.insert(0, str(REPO / "model_metamers_pytorch" / "deep_avsr" / "audio_visual"))
sys.path.insert(0, str(REPO))

from config import args as _cfg
from models.av_net import AVNet
from models.visual_frontend import VisualFrontend
import run_av_joint_metamers as J
import sweep_video_metamer as S

AV_W   = "/orcd/data/jhm/001/urops/aimee_yu/deep_avsr_weights/DeepAVSR_Weights/audio-visual.pt"
VF_W   = "/orcd/data/jhm/001/urops/aimee_yu/deep_avsr_weights/DeepAVSR_Weights/visual_frontend.pt"
DATA   = Path("/orcd/data/jhm/001/urops/aimee_yu/avsr_eval_subsets")
SWEEP  = Path("/orcd/data/jhm/001/urops/aimee_yu/results/avsr_video_metamer_sweep")
OUT    = Path("/orcd/data/jhm/001/urops/aimee_yu/results/avsr_temporal_sweep")

DATASET, CLIP = "lrw_eval_150", "ABOUT_00003"

# iter checkpoints to snapshot (0 = blurred init)
CHECKPOINTS    = [0, 500, 2000, 4000]
CKPT_LABELS    = ["blurred\ninit (t=0)", "iter 500", "iter 2000", "iter 4000\n(final)"]
# evenly-spaced time indices to display across columns
N_TIME_FRAMES  = 8   # how many frames to show across time


def log(m):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)


def blurred_init(ref_vid):
    x = ref_vid.view(-1, 1, 112, 112)
    for _ in range(3):
        x = F.avg_pool2d(x, 5, stride=1, padding=2)
    return x.view_as(ref_vid).clamp(S._PIX_LO, S._PIX_HI)


def optimize_checkpoints(vp, ref_vid, layer, audioBatch,
                         n_iters, video_step, tv_lambda,
                         use_robust, jitter_px, max_angle, scale_range,
                         checkpoints):
    """
    Run PGD and capture ALL frames (full clip) at each checkpoint.
    Returns dict {iter_idx: uint8 array (T, 112, 112)}.
    """
    snaps = {}
    vid = blurred_init(ref_vid)
    snaps[0] = J.frames_to_uint8(vid)   # blurred init

    check_set = set(checkpoints) - {0}
    with torch.no_grad():
        A_ref = vp(ref_vid, layer, audioBatch).detach()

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
            snaps[it] = J.frames_to_uint8(vid)
            log(f"      ckpt={it:4d}  match={match.item():.4f}")

    with torch.no_grad():
        final_dist = J.metamer_loss(A_ref, vp(vid, layer, audioBatch)).item()
    return snaps, final_dist


# ─────────────────────────────────────────────────────────────────────────────
def build_temporal_figure(all_snaps, real_u8, time_idxs):
    """
    all_snaps: list of dicts, each entry is:
        {"label": str, "cond_label": str, "snaps": {iter: uint8(T,H,W)}, "dist": float}
    real_u8: uint8 (T, H, W) — real video frames
    time_idxs: list of frame indices to show as columns
    """
    n_time  = len(time_idxs)
    n_ckpts = len(CHECKPOINTS)

    # Each "group" = one (layer × condition) = n_ckpts rows + 1 row for the real
    # We will show: [real] | [group1] | [group2] | ...
    groups = all_snaps   # list of dicts

    # Total rows: 1 real + len(groups) * n_ckpts + separator rows
    n_sep = len(groups) + 1      # a thin spacer above each group + one at top
    n_data_rows = 1 + len(groups) * n_ckpts
    n_rows = n_data_rows + n_sep

    cell_px = 112
    fig_w = n_time * cell_px / 72 + 2.8
    fig_h = n_rows * cell_px / 72 * 0.85 + 0.5

    fig, axes = plt.subplots(n_rows, n_time,
                             figsize=(fig_w, fig_h),
                             gridspec_kw={"hspace": 0.01, "wspace": 0.01})
    # make axes always 2D
    if n_time == 1:
        axes = axes[:, None]

    # helper: blank row
    def blank_row(row_idx, label="", color="#e8e8e8", fontsize=9):
        for c in range(n_time):
            ax = axes[row_idx, c]
            ax.set_facecolor(color)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)
        axes[row_idx, 0].text(0.02, 0.5, label, fontsize=fontsize,
                              fontweight="bold", va="center",
                              transform=axes[row_idx, 0].transAxes, color="#222")

    def show_strip(row_idx, frames_u8, row_label="", label_color="#444"):
        for ci, ti in enumerate(time_idxs):
            ax = axes[row_idx, ci]
            ax.imshow(frames_u8[ti], cmap="gray", vmin=0, vmax=255,
                      interpolation="nearest", aspect="auto")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_linewidth(0.4); sp.set_color("#aaa")
        # row label as y-axis text on the first cell
        axes[row_idx, 0].set_ylabel(row_label, fontsize=7.5, labelpad=2,
                                    color=label_color, rotation=0, ha="right", va="center")

    # Time-frame labels at top (column headers)
    for ci, ti in enumerate(time_idxs):
        axes[0, ci].set_title(f"t={ti}", fontsize=8, pad=2)

    # ── Row 0: separator ──
    blank_row(0, "  REAL VIDEO  (activation target — same frames for all columns)", "#c8dff7")

    # ── Row 1: real video strip ──
    show_strip(1, real_u8, "real")

    row_cursor = 2
    prev_cond = None
    for gidx, g in enumerate(groups):
        cond = g["cond_label"]
        if cond != prev_cond:
            blank_row(row_cursor, f"  ── {cond} ──", "#dce8d0", fontsize=8)
            prev_cond = cond
        else:
            blank_row(row_cursor, "", "#f4f4f4")
        row_cursor += 1

        snaps = g["snaps"]
        layer_lbl = g["label"]
        dist = g["dist"]
        for ki, ck in enumerate(CHECKPOINTS):
            lbl = f"{layer_lbl}\n{CKPT_LABELS[ki]}" + (f"\ndist={dist:.3f}" if ki == len(CHECKPOINTS)-1 else "")
            lc  = "#c00" if ki == len(CHECKPOINTS)-1 else "#444"
            show_strip(row_cursor, snaps[ck], lbl, lc)
            row_cursor += 1

    fig.suptitle(
        f"Lip-movement temporal sweep:  real-frame init → metamer generation by layer\n"
        f"Clip: {DATASET}/{CLIP}  |  Rows = layer × optimization iteration  |  Cols = time\n"
        f"Red labels = final metamer with activation match distance",
        fontsize=10, y=1.00)

    plt.subplots_adjust(left=0.18, right=0.99, top=0.97, bottom=0.01)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
def make_sidebyside_video(real_u8, meta_u8, out_mp4, out_png, fps=25):
    """Create side-by-side real | metamer MP4 + static PNG for presentation."""
    T, H, W = real_u8.shape
    border = 4
    gap    = 10
    title_h = 28
    total_w = W * 2 + gap + border * 4
    total_h = H + title_h + border * 2

    def make_frame(real_f, meta_f):
        canvas = np.full((total_h, total_w), 255, dtype=np.uint8)
        # paste real
        x0 = border
        canvas[title_h + border: title_h + border + H, x0: x0 + W] = real_f
        # paste metamer
        x1 = border + W + gap + border
        canvas[title_h + border: title_h + border + H, x1: x1 + W] = meta_f
        # labels
        canvas_bgr = cv.cvtColor(canvas, cv.COLOR_GRAY2BGR)
        cv.putText(canvas_bgr, "REAL VIDEO", (x0, title_h - 6),
                   cv.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 200), 1, cv.LINE_AA)
        cv.putText(canvas_bgr, "VIDEO METAMER (vf_features, real-frame init, dist=0.055)",
                   (x1 - 12, title_h - 6),
                   cv.FONT_HERSHEY_SIMPLEX, 0.40, (180, 20, 20), 1, cv.LINE_AA)
        return canvas_bgr

    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    vw = cv.VideoWriter(str(out_mp4), fourcc, fps, (total_w, total_h))
    for t in range(T):
        vw.write(make_frame(real_u8[t], meta_u8[t]))
    vw.release()
    log(f"Side-by-side video: {out_mp4}")

    # static PNG: use 6 evenly-spaced frames
    sel = np.linspace(0, T - 1, 6, dtype=int)
    rows = [make_frame(real_u8[t], meta_u8[t]) for t in sel]
    png_img = np.concatenate(rows, axis=0)
    cv.imwrite(str(out_png), png_img)
    log(f"Side-by-side PNG:   {out_png}")


# ─────────────────────────────────────────────────────────────────────────────
def main():
    OUT.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    avnet = AVNet(_cfg["TX_NUM_FEATURES"], _cfg["TX_ATTENTION_HEADS"], _cfg["TX_NUM_LAYERS"],
                  _cfg["PE_MAX_LENGTH"], _cfg["AUDIO_FEATURE_SIZE"], _cfg["TX_FEEDFORWARD_DIM"],
                  _cfg["TX_DROPOUT"], _cfg["NUM_CLASSES"])
    avnet.load_state_dict(torch.load(AV_W, map_location=device))
    avnet.eval().to(device)
    for p in avnet.parameters(): p.requires_grad_(False)

    vf = VisualFrontend()
    vf.load_state_dict(torch.load(VF_W, map_location=device))
    vf.eval().to(device)
    for p in vf.parameters(): p.requires_grad_(False)

    vp = S.VideoPath(avnet, vf)

    # Load clip
    ds_dir  = DATA / DATASET
    vid_raw = J.read_roi_frames(ds_dir / "video" / (CLIP + ".mp4"))
    aud_raw = J.read_audio_stft(ds_dir / "audio" / (CLIP + ".wav"))
    aud_raw, vid_raw, _ = J.align(aud_raw, vid_raw)
    ref_vid = torch.from_numpy(vid_raw).float().to(device)
    ref_aud = torch.from_numpy(aud_raw).unsqueeze(1).float().to(device)
    audioBatch = S.encode_audio(avnet, ref_aud).detach()
    real_u8 = J.frames_to_uint8(ref_vid)   # (T, 112, 112)
    T = real_u8.shape[0]
    time_idxs = list(np.linspace(0, T - 1, N_TIME_FRAMES, dtype=int))
    log(f"Clip T={T}, showing time frames: {time_idxs}")

    LAYERS = ["vf_features", "videoEncoder", "jointDecoder"]
    LAYER_LABELS = {
        "vf_features":  "VisualFrontend\nfeatures",
        "videoEncoder": "Video Encoder",
        "jointDecoder": "Joint Decoder",
    }

    conditions = [
        ("Real-frame init (no robustness)", False, 0,  0,  (1.0, 1.0), 0.00),
        ("Real-frame init + robustness + TV", True,  6, 12, (0.88, 1.12), 0.05),
    ]

    all_snaps = []
    best_meta_u8 = None   # will be vf_features, no-robustness (dist ≈ 0.055)

    for cond_label, robust, jitter, angle, scale, tv in conditions:
        for layer in LAYERS:
            # Try to load final iter from saved .pt (avoids re-running 4000 iters)
            pt_key = {"vf_features": "vf_real_init", "videoEncoder": "venc_real_rob_TV",
                      "jointDecoder": "jd_full_rob_TV"}
            pt_file = SWEEP / f"video_{pt_key.get(layer, layer)}.pt"
            use_saved = (not robust) and pt_file.exists() and layer == "vf_features"
            # We always re-run to get all checkpoints — saved .pt only has final iter
            log(f"--- {cond_label!r}  layer={layer} ---")
            snaps, dist = optimize_checkpoints(
                vp, ref_vid, layer, audioBatch,
                n_iters=4000, video_step=5.0, tv_lambda=tv,
                use_robust=robust, jitter_px=jitter,
                max_angle=angle, scale_range=scale,
                checkpoints=CHECKPOINTS)
            log(f"    final dist={dist:.4f}")

            # Override final-iter frames with saved .pt for vf_real_init if available
            if (not robust) and layer == "vf_features" and (SWEEP / "video_vf_real_init.pt").exists():
                saved = torch.load(SWEEP / "video_vf_real_init.pt", map_location="cpu")
                snaps[4000] = J.frames_to_uint8(saved.to(device))
                log(f"    loaded final iter from saved .pt (vf_real_init)")
                best_meta_u8 = snaps[4000]

            all_snaps.append({
                "label":      LAYER_LABELS[layer],
                "cond_label": cond_label,
                "snaps":      snaps,
                "dist":       dist,
            })

    # ── Figure A: temporal sweep ───────────────────────────────────────────
    log("Building temporal figure...")
    fig = build_temporal_figure(all_snaps, real_u8, time_idxs)
    fig_path = OUT / "iter_temporal.png"
    fig.savefig(fig_path, dpi=130, bbox_inches="tight")
    log(f"Figure saved: {fig_path}")
    plt.close(fig)
    # copy to local results
    import shutil
    local = REPO / "results" / "avsr_comparison_figures" / "iter_temporal.png"
    shutil.copy(fig_path, local)
    log(f"Copied to:    {local}")

    # ── Figure B: side-by-side video ──────────────────────────────────────
    if best_meta_u8 is None:
        # load from saved .pt
        saved = torch.load(SWEEP / "video_vf_real_init.pt", map_location="cpu")
        best_meta_u8 = J.frames_to_uint8(saved.to(device))

    sbs_mp4 = OUT / "best_sidebyside.mp4"
    sbs_png = OUT / "best_sidebyside_static.png"
    make_sidebyside_video(real_u8, best_meta_u8, sbs_mp4, sbs_png)
    # copy to local results
    shutil.copy(sbs_mp4, REPO / "results" / "avsr_comparison_figures" / "best_sidebyside.mp4")
    shutil.copy(sbs_png, REPO / "results" / "avsr_comparison_figures" / "best_sidebyside_static.png")

    log("=== ALL DONE ===")
    log(f"A) Temporal sweep figure : {local}")
    log(f"B) Side-by-side video    : {REPO}/results/avsr_comparison_figures/best_sidebyside.mp4")
    log(f"B) Side-by-side PNG      : {REPO}/results/avsr_comparison_figures/best_sidebyside_static.png")


if __name__ == "__main__":
    main()
