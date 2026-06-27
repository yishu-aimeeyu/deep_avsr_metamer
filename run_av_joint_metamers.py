"""
JOINT audio+video metamers for the AVSR eval subsets (small test sample).

Unlike run_av_eval_metamers.py (which holds the real video fixed and only
synthesises audio), this script synthesises BOTH modalities in INPUT space:

    * audio : STFT magnitude  -> Griffin-Lim -> wav        (optimisable)
    * video : grayscale 112x112 lip-ROI pixel frames        (optimisable)
              -> frozen VisualFrontend -> videoEncoder ...

Both are optimised jointly (Adam) to match the network's post-fusion
activations (jointDecoder by default) of the REAL (audio, video) clip. Because
we optimise the actual pixels, the video metamer can be rendered back to an
.mp4 / frame montage and viewed.

For each clip we run two conditions so you can see the effect of letting video
move:
    video_fixed     : optimise audio only, real video held fixed  (= main run)
    video_optimized : optimise audio AND video pixels jointly

This is an EXPLORATORY test (Adam in pixel space, natural clip length, no
MAIN_REQ_INPUT_LENGTH padding) so the rendered video is clean. Method therefore
differs slightly from the PGD/padded main run; treat numbers as qualitative.

Usage:
    cd /home/aimeeyu/mms_project
    python run_av_joint_metamers.py                       # 1 clip / dataset, 1000 iters
    python run_av_joint_metamers.py --limit-stim 2 --n-iters 1500
"""

import sys
import os
from pathlib import Path

# ── Conda env bootstrap ───────────────────────────────────────────────────────
_MMS_PY = "/home/aimeeyu/.conda/envs/mms/bin/python"
if Path(_MMS_PY).exists() and Path(sys.executable).resolve() != Path(_MMS_PY).resolve():
    print(f"[bootstrap] re-execing under {_MMS_PY}", flush=True)
    os.execv(_MMS_PY, [_MMS_PY, *sys.argv])

import csv
import json
import math
import time
import argparse
import random
import datetime

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal as scipy_signal
from scipy.io import wavfile
import scipy.signal as scisig
import torchaudio

REPO_ROOT = Path(__file__).parent
AV_DIR = REPO_ROOT / "model_metamers_pytorch" / "deep_avsr" / "audio_visual"
sys.path.insert(0, str(AV_DIR))

from config import args as _cfg
from models.av_net import AVNet
from models.visual_frontend import VisualFrontend
from utils.decoders import ctc_greedy_decode

# ── Defaults ──────────────────────────────────────────────────────────────────
AV_WEIGHTS = "/orcd/data/jhm/001/urops/aimee_yu/deep_avsr_weights/DeepAVSR_Weights/audio-visual.pt"
VF_WEIGHTS = "/orcd/data/jhm/001/urops/aimee_yu/deep_avsr_weights/DeepAVSR_Weights/visual_frontend.pt"
DATA_ROOT = Path("/orcd/data/jhm/001/urops/aimee_yu/avsr_eval_subsets")
OUT_ROOT = Path("/orcd/data/jhm/001/urops/aimee_yu/results/avsr_joint_metamers_test")
DATASETS = ["lrw_eval_150", "lrs2_eval_150"]

TARGET_SR = 16_000
TARGET_LAYER = "jointDecoder"

# Valid normalised-pixel range (grayscale in [0,1] after (x-mean)/std)
_PIX_MEAN = _cfg["NORMALIZATION_MEAN"]
_PIX_STD = _cfg["NORMALIZATION_STD"]
_PIX_LO = (0.0 - _PIX_MEAN) / _PIX_STD
_PIX_HI = (1.0 - _PIX_MEAN) / _PIX_STD


def parse_args():
    p = argparse.ArgumentParser(description="Joint audio+video metamers (small test).")
    p.add_argument("--weights", default=AV_WEIGHTS)
    p.add_argument("--vf-weights", default=VF_WEIGHTS)
    p.add_argument("--data-root", default=str(DATA_ROOT))
    p.add_argument("--out-root", default=str(OUT_ROOT))
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument("--target-layer", default=TARGET_LAYER)
    p.add_argument("--n-iters", type=int, default=4000)
    p.add_argument("--audio-step", type=float, default=2e-2, help="L2-normalised PGD step in STFT space")
    p.add_argument("--video-step", type=float, default=5.0, help="L2-normalised PGD step in pixel space")
    p.add_argument("--gl-iters", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-stim", type=int, default=1, help="Clips per dataset (default 1 = small test)")
    return p.parse_args()


def log(msg, logfile):
    line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if logfile is not None:
        with open(logfile, "a") as f:
            f.write(line + "\n")


def metamer_loss(target, current):
    num = torch.norm((target - current).flatten(1), dim=1)
    den = torch.norm(target.flatten(1), dim=1).clamp_min(1e-8)
    return (num / den).mean()


# ═══════════════════════════════════════════════════════════════════════════════
# AVNet wrapper: takes audio STFT + VIDEO FEATURES, exposes activations
# ═══════════════════════════════════════════════════════════════════════════════

class AVNetLatent(torch.nn.Module):
    def __init__(self, avnet):
        super().__init__()
        self.net = avnet

    def forward(self, audBatch, vidBatch=None):
        acts = {}
        if audBatch is not None:
            x = audBatch.transpose(0, 1).transpose(1, 2)
            x = self.net.audioConv(x)
            x = x.transpose(1, 2).transpose(0, 1)
            x = self.net.positionalEncoding(x)
            audioBatch = self.net.audioEncoder(x)
            acts["audioEncoder"] = audioBatch
        else:
            audioBatch = None

        if vidBatch is not None:
            v = self.net.positionalEncoding(vidBatch)
            videoBatch = self.net.videoEncoder(v)
        else:
            videoBatch = None

        if (audioBatch is not None) and (videoBatch is not None):
            joint = torch.cat([audioBatch, videoBatch], dim=2)
            joint = joint.transpose(0, 1).transpose(1, 2)
            joint = self.net.jointConv(joint)
            joint = joint.transpose(1, 2).transpose(0, 1)
            acts["jointConv"] = joint
        elif audioBatch is not None:
            joint = audioBatch
        elif videoBatch is not None:
            joint = videoBatch
        else:
            raise ValueError("Both audio and video missing.")

        joint = self.net.jointDecoder(joint)
        acts["jointDecoder"] = joint
        out = joint.transpose(0, 1).transpose(1, 2)
        out = self.net.outputConv(out)
        out = out.transpose(1, 2).transpose(0, 1)
        return F.log_softmax(out, dim=2), acts


# ═══════════════════════════════════════════════════════════════════════════════
# Video frame I/O
# ═══════════════════════════════════════════════════════════════════════════════

def read_roi_frames(video_path: Path) -> np.ndarray:
    """Return normalised ROI frames, shape (T, 1, 1, 112, 112)."""
    roiSize = _cfg["ROI_SIZE"]
    cap = cv.VideoCapture(str(video_path))
    rois = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        grayed = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) / 255
        grayed = cv.resize(grayed, (224, 224))
        roi = grayed[int(112 - roiSize / 2):int(112 + roiSize / 2),
                     int(112 - roiSize / 2):int(112 + roiSize / 2)]
        rois.append(roi)
    cap.release()
    if not rois:
        raise RuntimeError(f"No frames in {video_path}")
    inp = np.stack(rois, axis=0)               # (T, 112, 112)
    inp = np.expand_dims(inp, axis=[1, 2])      # (T, 1, 1, 112, 112)
    inp = (inp - _PIX_MEAN) / _PIX_STD
    return inp.astype(np.float32)


def frames_to_uint8(v: torch.Tensor) -> np.ndarray:
    """(T,1,1,112,112) normalised -> (T,112,112) uint8 grayscale in [0,255]."""
    g = v.detach().cpu().squeeze(1).squeeze(1)   # (T,112,112)
    g = (g * _PIX_STD + _PIX_MEAN).clamp(0, 1)
    return (g.numpy() * 255).astype(np.uint8)


def save_video_mp4(frames_u8: np.ndarray, out_path: Path, fps=25):
    T, H, W = frames_u8.shape
    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    vw = cv.VideoWriter(str(out_path), fourcc, fps, (W, H), isColor=True)
    for i in range(T):
        vw.write(cv.cvtColor(frames_u8[i], cv.COLOR_GRAY2BGR))
    vw.release()


def save_montage(frames_u8: np.ndarray, out_path: Path, n_cols=12):
    T = frames_u8.shape[0]
    idx = np.linspace(0, T - 1, min(n_cols, T)).round().astype(int)
    strip = np.concatenate([frames_u8[i] for i in idx], axis=1)
    cv.imwrite(str(out_path), strip)


# ═══════════════════════════════════════════════════════════════════════════════
# Audio I/O
# ═══════════════════════════════════════════════════════════════════════════════

def _stft_params():
    nperseg = int(TARGET_SR * _cfg["STFT_WIN_LENGTH"])
    noverlap = int(TARGET_SR * _cfg["STFT_OVERLAP"])
    return nperseg, nperseg - noverlap


def read_audio_stft(wav_path: Path) -> np.ndarray:
    sr, data = wavfile.read(str(wav_path))
    data = data.astype(np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(sr, TARGET_SR)
        data = scisig.resample_poly(data, TARGET_SR // g, sr // g).astype(np.float32)
        sr = TARGET_SR
    win_s, ovl_s = _cfg["STFT_WIN_LENGTH"], _cfg["STFT_OVERLAP"]
    min_len = sr * (win_s + 3 * (win_s - ovl_s))
    if len(data) < min_len:
        data = np.pad(data, int(np.ceil((min_len - len(data)) / 2)), "constant")
    data = data / np.max(np.abs(data))
    data = data / np.sqrt(np.sum(data ** 2) / len(data))
    nperseg = int(sr * win_s)
    noverlap = int(sr * ovl_s)
    _, _, stftVals = scipy_signal.stft(
        data, sr, window=_cfg["STFT_WINDOW"],
        nperseg=nperseg, noverlap=noverlap, boundary=None, padded=False)
    return np.abs(stftVals).T.astype(np.float32)   # (T_a, F)


def _pad_time(arr: np.ndarray, lp: int, rp: int) -> np.ndarray:
    """Zero-pad only along axis 0 (time), preserving all other dims."""
    pad_width = [(lp, rp)] + [(0, 0)] * (arr.ndim - 1)
    return np.pad(arr, pad_width, "constant")


def align(audInp: np.ndarray, vidInp: np.ndarray):
    """Pad so len(audInp) == 4*len(vidInp). Natural length (no req-len pad)."""
    if len(audInp) / 4 >= len(vidInp):
        inpLen = int(np.ceil(len(audInp) / 4))
        audInp = _pad_time(audInp, int(np.floor((4 * inpLen - len(audInp)) / 2)),
                           int(np.ceil((4 * inpLen - len(audInp)) / 2)))
        vidInp = _pad_time(vidInp, int(np.floor((inpLen - len(vidInp)) / 2)),
                           int(np.ceil((inpLen - len(vidInp)) / 2)))
    else:
        inpLen = len(vidInp)
        audInp = _pad_time(audInp, int(np.floor((4 * inpLen - len(audInp)) / 2)),
                           int(np.ceil((4 * inpLen - len(audInp)) / 2)))
    return audInp, vidInp, inpLen


def stft_to_wav(stft_mag: torch.Tensor, out_path: Path, gl_iters: int):
    win_len, hop_len = _stft_params()
    mag = stft_mag.detach().cpu().float()
    if mag.dim() == 3:
        mag = mag.squeeze(1)
    mag = mag.T.unsqueeze(0)
    gl = torchaudio.transforms.GriffinLim(
        n_fft=win_len, hop_length=hop_len, win_length=win_len,
        window_fn=torch.hann_window, n_iter=gl_iters, power=1.0)
    wav = gl(mag).squeeze(0)
    wav = wav / wav.abs().max().clamp_min(1e-8)
    wavfile.write(str(out_path), TARGET_SR, (wav.clamp(-1, 1) * 32767).short().numpy())


def decode(model, audBatch, vidBatch, lenBatch):
    with torch.no_grad():
        out, _ = model(audBatch, vidBatch)
    predBatch, _ = ctc_greedy_decode(out, lenBatch, _cfg["CHAR_TO_INDEX"]["<EOS>"])
    pred = predBatch[:][:-1]
    return "".join([_cfg["INDEX_TO_CHAR"][ix] for ix in pred.tolist()])


def load_labels(dataset_dir: Path) -> dict:
    labels = {}
    p = dataset_dir / "labels.csv"
    if p.exists():
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                labels[row.get("filename", "")] = row.get("word") or row.get("transcript") or ""
    return labels


# ═══════════════════════════════════════════════════════════════════════════════
# Optimisation
# ═══════════════════════════════════════════════════════════════════════════════

def _norm_grad(g):
    return g / (g.flatten().norm() + 1e-12)


def synth_audio_only(model, vf, ref_aud, ref_vid_feats, vidBatch_real, layer, opt, logfile):
    """video_fixed: optimise audio only (normalised-gradient PGD), video fixed."""
    with torch.no_grad():
        _, ref_acts = model(ref_aud, vidBatch_real)
    A_ref = ref_acts[layer].detach()

    rms = ref_aud.pow(2).mean().sqrt().clamp_min(1e-4)
    aud = torch.randn_like(ref_aud).abs() * rms

    for it in range(opt["n_iters"]):
        aud = aud.detach().requires_grad_(True)
        _, acts = model(aud, vidBatch_real)
        loss = metamer_loss(A_ref, acts[layer])
        loss.backward()
        with torch.no_grad():
            aud = (aud - opt["audio_step"] * _norm_grad(aud.grad)).clamp_min(0.0)
        if it % 200 == 0:
            log(f"        [video_fixed] iter {it:4d} loss {loss.item():.4f}", logfile)
    with torch.no_grad():
        _, fa = model(aud, vidBatch_real)
        dist = metamer_loss(A_ref, fa[layer]).item()
    return aud.detach(), dist


def synth_joint(model, vf, ref_aud, ref_vid_pix, layer, opt, logfile):
    """video_optimized: optimise audio STFT AND video pixels jointly (PGD)."""
    with torch.no_grad():
        feats_real = vf(ref_vid_pix)                # (T_v,1,512)
        _, ref_acts = model(ref_aud, feats_real)
    A_ref = ref_acts[layer].detach()

    rms = ref_aud.pow(2).mean().sqrt().clamp_min(1e-4)
    aud = torch.randn_like(ref_aud).abs() * rms
    vid = torch.rand_like(ref_vid_pix) * (_PIX_HI - _PIX_LO) + _PIX_LO

    for it in range(opt["n_iters"]):
        aud = aud.detach().requires_grad_(True)
        vid = vid.detach().requires_grad_(True)
        feats = vf(vid)
        _, acts = model(aud, feats)
        loss = metamer_loss(A_ref, acts[layer])
        loss.backward()
        with torch.no_grad():
            aud = (aud - opt["audio_step"] * _norm_grad(aud.grad)).clamp_min(0.0)
            vid = (vid - opt["video_step"] * _norm_grad(vid.grad)).clamp(_PIX_LO, _PIX_HI)
        if it % 200 == 0:
            log(f"        [video_optimized] iter {it:4d} loss {loss.item():.4f}", logfile)
    with torch.no_grad():
        feats = vf(vid)
        _, fa = model(aud, feats)
        dist = metamer_loss(A_ref, fa[layer]).item()
    return aud.detach(), vid.detach(), dist


def main():
    a = parse_args()
    opt = {"n_iters": a.n_iters, "audio_step": a.audio_step, "video_step": a.video_step, "gl_iters": a.gl_iters}
    layer = a.target_layer
    out_root = Path(a.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    logfile = out_root / "run.log"

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log("=" * 70, logfile)
    log(f"JOINT audio+video metamer test | device={device} layer={layer}", logfile)
    log(f"n_iters={a.n_iters} audio_step={a.audio_step} video_step={a.video_step} limit_stim={a.limit_stim}", logfile)
    log(f"out_root={out_root}", logfile)
    log("=" * 70, logfile)

    avnet = AVNet(_cfg["TX_NUM_FEATURES"], _cfg["TX_ATTENTION_HEADS"], _cfg["TX_NUM_LAYERS"],
                  _cfg["PE_MAX_LENGTH"], _cfg["AUDIO_FEATURE_SIZE"], _cfg["TX_FEEDFORWARD_DIM"],
                  _cfg["TX_DROPOUT"], _cfg["NUM_CLASSES"])
    avnet.load_state_dict(torch.load(a.weights, map_location=device))
    avnet.eval().to(device)
    for p in avnet.parameters():
        p.requires_grad_(False)
    model = AVNetLatent(avnet)

    vf = VisualFrontend()
    vf.load_state_dict(torch.load(a.vf_weights, map_location=device))
    vf.eval().to(device)
    for p in vf.parameters():
        p.requires_grad_(False)
    log("Models loaded.", logfile)

    rows = []
    for dataset in a.datasets:
        ds_dir = Path(a.data_root) / dataset
        labels = load_labels(ds_dir)
        videos = sorted((ds_dir / "video").glob("*.mp4"))[:a.limit_stim]
        for video_path in videos:
            stem = video_path.stem
            wav_path = ds_dir / "audio" / (stem + ".wav")
            gt = labels.get(stem, "")

            vid_pix = read_roi_frames(video_path)          # (T,1,1,112,112)
            audInp = read_audio_stft(wav_path)             # (T_a,F)
            audInp, vid_pix, inpLen = align(audInp, vid_pix)

            ref_aud = torch.from_numpy(audInp).unsqueeze(1).float().to(device)   # (T_a,1,F)
            ref_vid_pix = torch.from_numpy(vid_pix).float().to(device)           # (T_v,1,1,112,112)
            lenBatch = torch.tensor([inpLen]).int().to(device)
            with torch.no_grad():
                feats_real = vf(ref_vid_pix)
            vidBatch_real = feats_real.detach()

            clip_out = out_root / dataset / stem
            clip_out.mkdir(parents=True, exist_ok=True)

            # Reference renders + prediction
            real_u8 = frames_to_uint8(ref_vid_pix)
            save_video_mp4(real_u8, clip_out / "real_video.mp4")
            save_montage(real_u8, clip_out / "montage_real.png")
            pred_real_av = decode(model, ref_aud, vidBatch_real, lenBatch)

            log(f"=== {dataset}/{stem}  gt={gt!r}  T_a={ref_aud.shape[0]} T_v={inpLen} ===", logfile)
            log(f"    real(AV) pred: {pred_real_av!r}", logfile)

            # Condition 1: video fixed (audio-only metamer)
            t0 = time.time()
            aud_vf, dist_vf = synth_audio_only(model, vf, ref_aud, vidBatch_real, vidBatch_real, layer, opt, logfile)
            stft_to_wav(aud_vf, clip_out / "metamer_audio_videofixed.wav", opt["gl_iters"])
            torch.save(aud_vf.cpu(), clip_out / "metamer_stft_videofixed.pt")
            pred_vf = decode(model, aud_vf, vidBatch_real, lenBatch)
            log(f"    [video_fixed]     dist={dist_vf:.4f} ({time.time()-t0:.0f}s) pred={pred_vf!r}", logfile)

            # Condition 2: joint audio+video metamer
            t0 = time.time()
            aud_j, vid_j, dist_j = synth_joint(model, vf, ref_aud, ref_vid_pix, layer, opt, logfile)
            stft_to_wav(aud_j, clip_out / "metamer_audio_joint.wav", opt["gl_iters"])
            torch.save(aud_j.cpu(), clip_out / "metamer_stft_joint.pt")
            met_u8 = frames_to_uint8(vid_j)
            save_video_mp4(met_u8, clip_out / "metamer_video_joint.mp4")
            save_montage(met_u8, clip_out / "montage_metamer_video_joint.png")
            torch.save(vid_j.cpu(), clip_out / "metamer_video_joint.pt")
            with torch.no_grad():
                feats_j = vf(vid_j)
            pred_j = decode(model, aud_j, feats_j.detach(), lenBatch)
            log(f"    [video_optimized] dist={dist_j:.4f} ({time.time()-t0:.0f}s) pred={pred_j!r}", logfile)

            rows.append({
                "dataset": dataset, "clip": stem, "ground_truth": gt,
                "target_layer": layer, "T_audio": int(ref_aud.shape[0]), "T_video": int(inpLen),
                "pred_real_av": pred_real_av,
                "dist_video_fixed": round(dist_vf, 4), "pred_video_fixed": pred_vf,
                "dist_video_optimized": round(dist_j, 4), "pred_video_optimized": pred_j,
                "out_dir": str(clip_out),
            })

            del ref_aud, ref_vid_pix, vidBatch_real, feats_real
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    csv_path = out_root / "joint_comparison.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f"DONE. {len(rows)} clips. CSV: {csv_path}", logfile)


if __name__ == "__main__":
    main()
