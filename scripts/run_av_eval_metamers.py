"""
Generate AUDIO metamers for the audio-visual eval subsets (LRW + LRS2) using the
trained Deep AVSR AVNet, holding the REAL video fixed.

For every clip we synthesise an optimised STFT-magnitude (PGD) that matches the
network's post-fusion activations of the reference clip, then reconstruct audio
with Griffin-Lim. The metamer is always the audio; the video features are held
fixed at the real clip's values. This lets us compare:

    ao_input : video = None      -> match {jointDecoder}
    av_input : real video fixed  -> match {jointConv, jointDecoder}

`jointConv` only exists when video is present (it is the fusion conv), so it is
generated for av_input only. `jointDecoder` is generated under BOTH conditions
and is the controlled audio-only-vs-audio+video comparison.

This mirrors run_audio_visual_42_metamers.py (same PGD / Griffin-Lim machinery,
n_iters=500, init=noise, gl_iters=64) but adds the video pathway.

The run is resumable: every completed (dataset, condition, layer, clip) unit is
appended to progress.jsonl. Re-running skips already-finished units, so an
interrupted job picks up where it left off.

Usage:
    cd /home/aimeeyu/mms_project/scripts
    python run_av_eval_metamers.py                  # full run, both datasets
    python run_av_eval_metamers.py --limit-stim 2   # quick smoke test
"""

import sys
import os
from pathlib import Path

# ── Conda env bootstrap (heavy deps live in the `mms` env) ────────────────────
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

# ── Path setup ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).parent.parent
AV_DIR = REPO_ROOT / "model_metamers_pytorch" / "deep_avsr" / "audio_visual"
sys.path.insert(0, str(AV_DIR))  # config, models.av_net, models.visual_frontend, utils.decoders

from config import args as _cfg
from models.av_net import AVNet
from models.visual_frontend import VisualFrontend
from utils.decoders import ctc_greedy_decode

# ── Defaults (overridable via CLI) ────────────────────────────────────────────
AV_WEIGHTS = "/orcd/data/jhm/001/urops/aimee_yu/deep_avsr_weights/DeepAVSR_Weights/audio-visual.pt"
VF_WEIGHTS = "/orcd/data/jhm/001/urops/aimee_yu/deep_avsr_weights/DeepAVSR_Weights/visual_frontend.pt"
DATA_ROOT = Path("/orcd/data/jhm/001/urops/aimee_yu/avsr_eval_subsets")
OUT_ROOT = Path("/orcd/data/jhm/001/urops/aimee_yu/results/avsr_eval_metamers")

DATASETS = ["lrw_eval_150", "lrs2_eval_150"]

N_ITERS = 500       # PGD iterations
STEP_SIZE = 1e-2    # L2-normalised gradient step in STFT space
EPS = 1e3           # L2 epsilon (effectively unbounded for metamers)
INIT = "noise"      # "noise" = Gaussian noise at ref RMS (correct metamer init)
GL_ITERS = 64       # Griffin-Lim iterations for wav reconstruction
TARGET_SR = 16_000

# condition -> layers to match. jointConv requires video, so it is av_input only.
CONDITION_LAYERS = {
    "ao_input": ["jointDecoder"],
    "av_input": ["jointConv", "jointDecoder"],
}


def parse_args():
    p = argparse.ArgumentParser(description="Generate AV-context audio metamers for LRW/LRS2 eval subsets.")
    p.add_argument("--weights", default=AV_WEIGHTS, help="AVNet checkpoint")
    p.add_argument("--vf-weights", default=VF_WEIGHTS, help="VisualFrontend checkpoint")
    p.add_argument("--data-root", default=str(DATA_ROOT), help="Root of avsr_eval_subsets")
    p.add_argument("--out-root", default=str(OUT_ROOT), help="Output root directory")
    p.add_argument("--datasets", nargs="+", default=DATASETS, help="Dataset subfolders to process")
    p.add_argument("--conditions", nargs="+", default=list(CONDITION_LAYERS.keys()),
                   choices=list(CONDITION_LAYERS.keys()), help="Which conditions to run")
    p.add_argument("--n-iters", type=int, default=N_ITERS)
    p.add_argument("--step-size", type=float, default=STEP_SIZE)
    p.add_argument("--eps", type=float, default=EPS)
    p.add_argument("--init", choices=["noise", "ref"], default=INIT)
    p.add_argument("--gl-iters", type=int, default=GL_ITERS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-stim", type=int, default=0, help="Optional: only first N clips per dataset (smoke test)")
    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
# Logging helper
# ═══════════════════════════════════════════════════════════════════════════════

def log(msg, logfile):
    stamp = datetime.datetime.now().strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    if logfile is not None:
        with open(logfile, "a") as f:
            f.write(line + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
# Scale-invariant L2 match loss (Feather et al. eq. 1)
# ═══════════════════════════════════════════════════════════════════════════════

def metamer_loss(target: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    num = torch.norm((target - current).flatten(1), dim=1)
    den = torch.norm(target.flatten(1), dim=1).clamp_min(1e-8)
    return (num / den).mean()


# ═══════════════════════════════════════════════════════════════════════════════
# AVNet wrapper exposing post-fusion activations, accepting optional video
# ═══════════════════════════════════════════════════════════════════════════════

class AVNetLatent(torch.nn.Module):
    """Wrap trained AVNet; return log-probs and a dict of intermediate activations.

    audBatch: (T_a, B, F)  STFT magnitude (optimisable)
    vidBatch: (T_v, B, 512) visual-frontend features, or None (audio-only path)

    When vidBatch is given, T_a == 4 * T_v must hold so audioConv output aligns
    with the video time axis for the fusion concat.
    """

    def __init__(self, avnet: AVNet):
        super().__init__()
        self.net = avnet

    def forward(self, audBatch, vidBatch=None):
        acts = {}

        if audBatch is not None:
            x = audBatch.transpose(0, 1).transpose(1, 2)   # (B, F, T_a)
            x = self.net.audioConv(x)                       # (B, dModel, T_a/4)
            x = x.transpose(1, 2).transpose(0, 1)           # (T_a/4, B, dModel)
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
            raise ValueError("Both audio and video inputs missing.")

        joint = self.net.jointDecoder(joint)
        acts["jointDecoder"] = joint

        out = joint.transpose(0, 1).transpose(1, 2)
        out = self.net.outputConv(out)
        out = out.transpose(1, 2).transpose(0, 1)
        output = F.log_softmax(out, dim=2)
        return output, acts


# ═══════════════════════════════════════════════════════════════════════════════
# Visual frontend feature extraction (in-memory, no ffmpeg)
# ═══════════════════════════════════════════════════════════════════════════════

def extract_visual_features(video_path: Path, vf: VisualFrontend, device) -> np.ndarray:
    """Grayscale -> resize 224 -> centre-crop ROI -> normalise -> VisualFrontend.

    Returns (T_v, 512) numpy array of per-frame visual features.
    """
    roiSize = _cfg["ROI_SIZE"]
    normMean = _cfg["NORMALIZATION_MEAN"]
    normStd = _cfg["NORMALIZATION_STD"]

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

    if len(rois) == 0:
        raise RuntimeError(f"No frames read from {video_path}")

    inp = np.stack(rois, axis=0)                 # (T, 112, 112)
    inp = np.expand_dims(inp, axis=[1, 2])        # (T, 1, 1, 112, 112)
    inp = (inp - normMean) / normStd
    batch = torch.from_numpy(inp).float().to(device)
    vf.eval()
    with torch.no_grad():
        out = vf(batch)                           # (T, 1, 512)
    out = torch.squeeze(out, dim=1).cpu().numpy()  # (T, 512)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Audio + video alignment (replicates data/utils.prepare_main_input padding)
# ═══════════════════════════════════════════════════════════════════════════════

def _stft_params():
    nperseg = int(TARGET_SR * _cfg["STFT_WIN_LENGTH"])
    noverlap = int(TARGET_SR * _cfg["STFT_OVERLAP"])
    return nperseg, nperseg - noverlap


def prepare_av_input(wav_path: Path, vid_feats: np.ndarray, device):
    """Build aligned (audBatch, vidBatch, lenBatch) tensors.

    Audio STFT magnitude and video features are zero-padded so that
    len(audInp) == 4 * len(vidInp) >= 4 * MAIN_REQ_INPUT_LENGTH, matching the
    model's expected input layout.

    Returns:
        ref_audBatch : (T_a, 1, F) float32 on device
        vidBatch     : (T_v, 1, 512) float32 on device
        lenBatch     : (1,) int on device  (== T_v)
    """
    sr, data = wavfile.read(str(wav_path))
    data = data.astype(np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(sr, TARGET_SR)
        data = scisig.resample_poly(data, TARGET_SR // g, sr // g).astype(np.float32)
        sr = TARGET_SR

    win_s = _cfg["STFT_WIN_LENGTH"]
    ovl_s = _cfg["STFT_OVERLAP"]
    min_len = sr * (win_s + 3 * (win_s - ovl_s))
    if len(data) < min_len:
        pad = int(np.ceil((min_len - len(data)) / 2))
        data = np.pad(data, pad, "constant")

    data = data / np.max(np.abs(data))
    # unit-power normalisation (as in prepare_main_input)
    data = data / np.sqrt(np.sum(data ** 2) / len(data))

    nperseg = int(sr * win_s)
    noverlap = int(sr * ovl_s)
    _, _, stftVals = scipy_signal.stft(
        data, sr, window=_cfg["STFT_WINDOW"],
        nperseg=nperseg, noverlap=noverlap, boundary=None, padded=False,
    )
    audInp = np.abs(stftVals).T   # (T_a, F)
    vidInp = vid_feats            # (T_v, 512)

    reqInpLen = _cfg["MAIN_REQ_INPUT_LENGTH"]

    # Align so len(audInp) == 4 * len(vidInp)
    if len(audInp) / 4 >= len(vidInp):
        inpLen = int(np.ceil(len(audInp) / 4))
        lp = int(np.floor((4 * inpLen - len(audInp)) / 2))
        rp = int(np.ceil((4 * inpLen - len(audInp)) / 2))
        audInp = np.pad(audInp, ((lp, rp), (0, 0)), "constant")
        lp = int(np.floor((inpLen - len(vidInp)) / 2))
        rp = int(np.ceil((inpLen - len(vidInp)) / 2))
        vidInp = np.pad(vidInp, ((lp, rp), (0, 0)), "constant")
    else:
        inpLen = len(vidInp)
        lp = int(np.floor((4 * inpLen - len(audInp)) / 2))
        rp = int(np.ceil((4 * inpLen - len(audInp)) / 2))
        audInp = np.pad(audInp, ((lp, rp), (0, 0)), "constant")

    # Extend to the minimum required input length
    if inpLen < reqInpLen:
        lp = int(np.floor((reqInpLen - inpLen) / 2))
        rp = int(np.ceil((reqInpLen - inpLen) / 2))
        audInp = np.pad(audInp, ((4 * lp, 4 * rp), (0, 0)), "constant")
        vidInp = np.pad(vidInp, ((lp, rp), (0, 0)), "constant")

    inpLen = len(vidInp)
    assert len(audInp) == 4 * len(vidInp), (len(audInp), len(vidInp))

    ref_audBatch = torch.from_numpy(audInp).unsqueeze(1).float().to(device)   # (T_a, 1, F)
    vidBatch = torch.from_numpy(vidInp).unsqueeze(1).float().to(device)       # (T_v, 1, 512)
    lenBatch = torch.tensor([inpLen]).int().to(device)
    return ref_audBatch, vidBatch, lenBatch


def stft_to_wav(stft_mag: torch.Tensor, out_path: Path, gl_iters: int):
    win_len, hop_len = _stft_params()
    mag = stft_mag.detach().cpu().float()
    if mag.dim() == 3:
        mag = mag.squeeze(1)       # (T, F)
    mag = mag.T.unsqueeze(0)       # (1, F, T)
    gl = torchaudio.transforms.GriffinLim(
        n_fft=win_len, hop_length=hop_len, win_length=win_len,
        window_fn=torch.hann_window, n_iter=gl_iters, power=1.0,
    )
    wav = gl(mag).squeeze(0)
    wav = wav / wav.abs().max().clamp_min(1e-8)
    wav_int16 = (wav.clamp(-1, 1) * 32767).short().numpy()
    wavfile.write(str(out_path), TARGET_SR, wav_int16)


# ═══════════════════════════════════════════════════════════════════════════════
# PGD synthesis in STFT-magnitude space, matching one target layer
# ═══════════════════════════════════════════════════════════════════════════════

def synthesize(model, ref_audBatch, vidBatch, layer, opt, logfile):
    with torch.no_grad():
        _, ref_acts = model(ref_audBatch, vidBatch)
    A_ref = ref_acts[layer].detach()

    if opt["init"] == "ref":
        x = ref_audBatch.clone()
    else:
        rms = ref_audBatch.pow(2).mean().sqrt().clamp_min(1e-4)
        x = torch.randn_like(ref_audBatch).abs() * rms

    history = []
    for it in range(opt["n_iters"]):
        x = x.detach().requires_grad_(True)
        _, acts = model(x, vidBatch)
        loss = metamer_loss(A_ref, acts[layer])
        loss.backward()
        with torch.no_grad():
            g = x.grad
            g_norm = g / (g.flatten().norm() + 1e-12)
            x_new = x - opt["step_size"] * g_norm
            delta = x_new - ref_audBatch
            d_norm = delta.flatten().norm()
            if d_norm > opt["eps"]:
                delta = delta * (opt["eps"] / d_norm)
            x = (ref_audBatch + delta).clamp_min(0.0)
        if it % 100 == 0:
            history.append(loss.item())
            log(f"        iter {it:4d}  loss {loss.item():.4f}", logfile)

    with torch.no_grad():
        _, final_acts = model(x, vidBatch)
        dist = metamer_loss(A_ref, final_acts[layer]).item()
    return x, history, dist


def decode(model, audBatch, vidBatch, lenBatch):
    with torch.no_grad():
        out, _ = model(audBatch, vidBatch)
    predBatch, _ = ctc_greedy_decode(out, lenBatch, _cfg["CHAR_TO_INDEX"]["<EOS>"])
    pred = predBatch[:][:-1]
    return "".join([_cfg["INDEX_TO_CHAR"][ix] for ix in pred.tolist()])


# ═══════════════════════════════════════════════════════════════════════════════
# Ground-truth labels
# ═══════════════════════════════════════════════════════════════════════════════

def load_labels(dataset_dir: Path) -> dict:
    """filename -> ground-truth text (word for LRW, transcript for LRS2)."""
    labels = {}
    csv_path = dataset_dir / "labels.csv"
    if not csv_path.exists():
        return labels
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("filename", "")
            text = row.get("word") or row.get("transcript") or ""
            labels[name] = text
    return labels


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    a = parse_args()
    opt = {
        "n_iters": a.n_iters, "step_size": a.step_size, "eps": a.eps,
        "init": a.init, "gl_iters": a.gl_iters,
    }
    out_root = Path(a.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    logfile = out_root / "run.log"
    progress_file = out_root / "progress.jsonl"

    # Resume set: keys already completed
    done = set()
    if progress_file.exists():
        with open(progress_file) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    done.add((rec["dataset"], rec["condition"], rec["layer"], rec["clip"]))
                except (json.JSONDecodeError, KeyError):
                    continue

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log("=" * 70, logfile)
    log(f"AV eval-subset metamer run | device={device}", logfile)
    log(f"datasets={a.datasets} conditions={a.conditions}", logfile)
    log(f"n_iters={a.n_iters} init={a.init} gl_iters={a.gl_iters} seed={a.seed}", logfile)
    log(f"out_root={out_root}", logfile)
    log(f"resuming: {len(done)} units already complete", logfile)
    log("=" * 70, logfile)

    (out_root / "run_config.json").write_text(json.dumps({
        "weights": a.weights, "vf_weights": a.vf_weights,
        "data_root": a.data_root, "out_root": str(out_root),
        "datasets": a.datasets, "conditions": a.conditions,
        "condition_layers": {k: CONDITION_LAYERS[k] for k in a.conditions},
        "n_iters": a.n_iters, "step_size": a.step_size, "eps": a.eps,
        "init": a.init, "gl_iters": a.gl_iters, "seed": a.seed,
        "limit_stim": a.limit_stim,
    }, indent=2))

    # Models
    avnet = AVNet(
        _cfg["TX_NUM_FEATURES"], _cfg["TX_ATTENTION_HEADS"], _cfg["TX_NUM_LAYERS"],
        _cfg["PE_MAX_LENGTH"], _cfg["AUDIO_FEATURE_SIZE"], _cfg["TX_FEEDFORWARD_DIM"],
        _cfg["TX_DROPOUT"], _cfg["NUM_CLASSES"],
    )
    avnet.load_state_dict(torch.load(a.weights, map_location=device))
    avnet.eval()
    avnet.to(device)
    model = AVNetLatent(avnet)
    log(f"Loaded AVNet from {a.weights}", logfile)

    vf = VisualFrontend()
    vf.load_state_dict(torch.load(a.vf_weights, map_location=device))
    vf.eval()
    vf.to(device)
    log(f"Loaded VisualFrontend from {a.vf_weights}", logfile)

    # Count total work units for progress reporting
    plan = []  # (dataset, clip_stem, video_path, wav_path)
    for dataset in a.datasets:
        ds_dir = Path(a.data_root) / dataset
        videos = sorted((ds_dir / "video").glob("*.mp4"))
        if a.limit_stim > 0:
            videos = videos[:a.limit_stim]
        for v in videos:
            wav = ds_dir / "audio" / (v.stem + ".wav")
            plan.append((dataset, v.stem, v, wav))

    total_units = sum(
        len(CONDITION_LAYERS[cond])
        for (_d, _s, _v, _w) in plan
        for cond in a.conditions
    )
    log(f"Total work units (clip x condition x layer): {total_units}", logfile)

    unit_idx = 0
    t_start = time.time()

    for dataset in a.datasets:
        ds_dir = Path(a.data_root) / dataset
        labels = load_labels(ds_dir)
        clips = [(s, v, w) for (d, s, v, w) in plan if d == dataset]

        for stem, video_path, wav_path in clips:
            gt = labels.get(stem, "")

            # Visual features computed once per clip, reused across conditions/layers
            vid_feats = None
            ref_audBatch = vidBatch = lenBatch = None

            for condition in a.conditions:
                layers = CONDITION_LAYERS[condition]
                use_video = (condition == "av_input")

                for layer in layers:
                    unit_idx += 1
                    key = (dataset, condition, layer, stem)
                    if key in done:
                        log(f"[{unit_idx}/{total_units}] SKIP (done) {dataset}/{condition}/{layer}/{stem}", logfile)
                        continue

                    # Lazily prepare inputs the first time we actually need them
                    if ref_audBatch is None:
                        try:
                            vid_feats = extract_visual_features(video_path, vf, device)
                            ref_audBatch, vidBatch, lenBatch = prepare_av_input(wav_path, vid_feats, device)
                        except Exception as e:  # noqa: BLE001
                            log(f"[{unit_idx}/{total_units}] ERROR prepare {dataset}/{stem}: {e}", logfile)
                            break

                    vb = vidBatch if use_video else None

                    log(f"[{unit_idx}/{total_units}] {dataset}/{condition}/{layer}/{stem} "
                        f"(T_a={ref_audBatch.shape[0]}, T_v={vidBatch.shape[0]})", logfile)

                    # Deterministic-but-unique seed per unit
                    local_seed = a.seed + unit_idx
                    random.seed(local_seed)
                    np.random.seed(local_seed)
                    torch.manual_seed(local_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(local_seed)

                    t0 = time.time()
                    met_stft, history, dist = synthesize(model, ref_audBatch, vb, layer, opt, logfile)
                    elapsed = time.time() - t0

                    # Save artefacts
                    stim_out = out_root / dataset / condition / layer / stem
                    stim_out.mkdir(parents=True, exist_ok=True)
                    metamer_wav = stim_out / "metamer_audio.wav"
                    stft_to_wav(met_stft, metamer_wav, opt["gl_iters"])
                    torch.save(met_stft.cpu(), stim_out / "metamer_stft.pt")
                    (stim_out / "match_distance.txt").write_text(f"{layer}\t{dist:.6f}\n")

                    # Sanity-check predictions (greedy), from the activation-space tensors
                    try:
                        pred_orig = decode(model, ref_audBatch, vb, lenBatch)
                    except Exception as e:  # noqa: BLE001
                        pred_orig = f"ERROR:{e}"
                    try:
                        pred_met = decode(model, met_stft, vb, lenBatch)
                    except Exception as e:  # noqa: BLE001
                        pred_met = f"ERROR:{e}"

                    log(f"        dist={dist:.4f}  {elapsed:.1f}s  "
                        f"gt={gt!r} orig={pred_orig!r} met={pred_met!r}", logfile)

                    rec = {
                        "dataset": dataset, "condition": condition, "layer": layer,
                        "clip": stem, "ground_truth": gt,
                        "pred_original": pred_orig, "pred_metamer": pred_met,
                        "match_distance": dist, "loss_history": history,
                        "elapsed_sec": round(elapsed, 2),
                        "metamer_wav": str(metamer_wav),
                        "T_audio": int(ref_audBatch.shape[0]),
                        "T_video": int(vidBatch.shape[0]),
                    }
                    with open(progress_file, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    done.add(key)

            # free per-clip GPU tensors
            del ref_audBatch, vidBatch, lenBatch, vid_feats
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Consolidate progress.jsonl -> comparison.csv
    write_csv(progress_file, out_root / "comparison.csv")

    total_elapsed = time.time() - t_start
    log(f"DONE. wall time this run: {total_elapsed/60:.1f} min", logfile)
    log(f"Consolidated CSV: {out_root / 'comparison.csv'}", logfile)


def write_csv(progress_file: Path, csv_path: Path):
    if not progress_file.exists():
        return
    fields = ["dataset", "condition", "layer", "clip", "ground_truth",
              "pred_original", "pred_metamer", "match_distance", "elapsed_sec",
              "T_audio", "T_video", "metamer_wav"]
    rows = []
    with open(progress_file) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.append({k: rec.get(k, "") for k in fields})
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
