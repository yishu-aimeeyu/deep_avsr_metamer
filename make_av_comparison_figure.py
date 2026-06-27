"""
Build slide-ready real-vs-metamer comparison assets for an AVSR clip:

  * a composite PNG  (real vs metamer video frame strips + audio spectrograms)
  * a side-by-side MP4 (real | metamer video frames, 25 fps, no audio track
    because ffmpeg is unavailable on this node)

Pulls from the joint-metamer test outputs by default, but the metamer video /
audio can be overridden (e.g. to feature a recognizable sweep result).

Usage:
    cd /home/aimeeyu/mms_project
    python make_av_comparison_figure.py --dataset lrw_eval_150 --clip ABOUT_00003
    python make_av_comparison_figure.py --dataset lrw_eval_150 --clip ABOUT_00003 \
        --metamer-video-pt results/avsr_video_metamer_sweep/video_vf_features_4k_TV.pt \
        --tag vf_features_TV
"""

import sys
import os
from pathlib import Path

_MMS_PY = "/home/aimeeyu/.conda/envs/mms/bin/python"
if Path(_MMS_PY).exists() and Path(sys.executable).resolve() != Path(_MMS_PY).resolve():
    print(f"[bootstrap] re-execing under {_MMS_PY}", flush=True)
    os.execv(_MMS_PY, [_MMS_PY, *sys.argv])

import argparse
import numpy as np
import torch
import cv2 as cv
from scipy import signal as scipy_signal
from scipy.io import wavfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).parent
sys.path.insert(0, str(REPO_ROOT / "model_metamers_pytorch" / "deep_avsr" / "audio_visual"))
import run_av_joint_metamers as J

DATA_ROOT = Path("/orcd/data/jhm/001/urops/aimee_yu/avsr_eval_subsets")
JOINT_ROOT = Path("/orcd/data/jhm/001/urops/aimee_yu/results/avsr_joint_metamers_test")
OUT_ROOT = Path("/orcd/data/jhm/001/urops/aimee_yu/results/avsr_comparison_figures")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--clip", required=True)
    p.add_argument("--joint-root", default=str(JOINT_ROOT))
    p.add_argument("--metamer-video-pt", default=None,
                   help="Override metamer video tensor (.pt, normalised frames)")
    p.add_argument("--metamer-audio-wav", default=None,
                   help="Override metamer audio wav")
    p.add_argument("--tag", default="joint", help="Label/suffix for outputs")
    p.add_argument("--out-root", default=str(OUT_ROOT))
    return p.parse_args()


def spectrogram_db(wav_path):
    sr, x = wavfile.read(str(wav_path))
    x = x.astype(np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if np.max(np.abs(x)) > 0:
        x = x / np.max(np.abs(x))
    f, t, Z = scipy_signal.stft(x, sr, window="hann", nperseg=512, noverlap=384)
    S = 20 * np.log10(np.abs(Z) + 1e-6)
    return f, t, S


def frame_strip(frames_u8, n_cols=10):
    T = frames_u8.shape[0]
    idx = np.linspace(0, T - 1, min(n_cols, T)).round().astype(int)
    return np.concatenate([frames_u8[i] for i in idx], axis=1)


def main():
    a = parse_args()
    out_root = Path(a.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    ds_dir = DATA_ROOT / a.dataset
    video_path = ds_dir / "video" / (a.clip + ".mp4")
    real_wav = ds_dir / "audio" / (a.clip + ".wav")
    clip_out = Path(a.joint_root) / a.dataset / a.clip

    # Real video frames (normalised -> uint8)
    real_pix = torch.from_numpy(J.read_roi_frames(video_path)).float()
    real_u8 = J.frames_to_uint8(real_pix)

    # Metamer video frames
    met_pt = a.metamer_video_pt or (clip_out / "metamer_video_joint.pt")
    met_pix = torch.load(met_pt, map_location="cpu")
    met_u8 = J.frames_to_uint8(met_pix)

    # Audio
    met_audio_joint = a.metamer_audio_wav or (clip_out / "metamer_audio_joint.wav")
    met_audio_vf = clip_out / "metamer_audio_videofixed.wav"

    # ── Composite figure ──────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1.4, 1.4])

    axr = fig.add_subplot(gs[0, :])
    axr.imshow(frame_strip(real_u8), cmap="gray", vmin=0, vmax=255)
    axr.set_title("REAL video (lip ROI)", loc="left", fontsize=11)
    axr.set_xticks([]); axr.set_yticks([])

    axm = fig.add_subplot(gs[1, :])
    axm.imshow(frame_strip(met_u8), cmap="gray", vmin=0, vmax=255)
    axm.set_title(f"METAMER video ({a.tag})", loc="left", fontsize=11)
    axm.set_xticks([]); axm.set_yticks([])

    specs = [
        (real_wav, "REAL audio", gs[2, 0]),
        (met_audio_vf, "METAMER audio (video fixed)", gs[2, 1]),
        (met_audio_joint, "METAMER audio (joint)", gs[2, 2]),
    ]
    for wav_path, title, cell in specs:
        ax = fig.add_subplot(cell)
        if Path(wav_path).exists():
            f, t, S = spectrogram_db(wav_path)
            ax.pcolormesh(t, f / 1000, S, shading="auto", cmap="magma", vmin=-80, vmax=0)
            ax.set_ylabel("kHz", fontsize=8)
            ax.set_xlabel("s", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=7)

    # waveforms row
    for wav_path, title, col in [(real_wav, "REAL", 0),
                                 (met_audio_vf, "video-fixed", 1),
                                 (met_audio_joint, "joint", 2)]:
        ax = fig.add_subplot(gs[3, col])
        if Path(wav_path).exists():
            sr, x = wavfile.read(str(wav_path))
            x = x.astype(np.float32)
            x = x / (np.max(np.abs(x)) + 1e-9)
            ax.plot(np.linspace(0, len(x) / sr, len(x)), x, lw=0.4)
            ax.set_xlabel("s", fontsize=8)
        ax.set_title(f"waveform: {title}", fontsize=9)
        ax.tick_params(labelsize=7)

    fig.suptitle(f"Real vs metamer — {a.dataset}/{a.clip}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig_path = out_root / f"compare_{a.dataset}_{a.clip}_{a.tag}.png"
    fig.savefig(fig_path, dpi=130)
    print(f"figure: {fig_path}")

    # ── Side-by-side video (real | metamer), no audio ─────────────────────────
    T = min(real_u8.shape[0], met_u8.shape[0])
    H, W = real_u8.shape[1], real_u8.shape[2]
    gap = 8
    vid_path = out_root / f"sidebyside_{a.dataset}_{a.clip}_{a.tag}.mp4"
    vw = cv.VideoWriter(str(vid_path), cv.VideoWriter_fourcc(*"mp4v"), 25, (2 * W + gap, H + 24), isColor=True)
    for i in range(T):
        canvas = np.zeros((H + 24, 2 * W + gap, 3), np.uint8)
        canvas[24:, :W] = cv.cvtColor(real_u8[i], cv.COLOR_GRAY2BGR)
        canvas[24:, W + gap:] = cv.cvtColor(met_u8[i], cv.COLOR_GRAY2BGR)
        cv.putText(canvas, "REAL", (4, 16), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv.putText(canvas, f"METAMER ({a.tag})", (W + gap + 4, 16), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        vw.write(canvas)
    vw.release()
    print(f"video : {vid_path}")


if __name__ == "__main__":
    main()
