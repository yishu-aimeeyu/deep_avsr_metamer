"""
Generate audio metamers for the AO vs AV-Late model comparison.

Two phoneme-CTC models from avsr_audio_metamers/:
  - AudioNet (ao):      audio encoder trained on audio alone
  - AVNet   (av_late):  same audio-encoder architecture, weights shaped by AV backprop

For each model, metamers are synthesised (PGD in STFT-magnitude space) to match
activations at every audio-stream layer:
  audioConv, audioEncoder.layers.{0..5}

This lets us compare, layer by layer, how AV training reshapes the audio
representations' invariances relative to audio-only training.

Stimuli: lrw_eval_150, lrs2_eval_150

Output root: OUT_ROOT / {ao,av_late} / {dataset} / {layer_tag} / {clip} /
  metamer_audio.wav   – Griffin-Lim reconstruction
  metamer_stft.pt     – raw STFT magnitude tensor
  match_distance.txt  – final Feather et al. L2 distance

Resumable: every completed (model, dataset, layer, clip) unit is appended to
progress.jsonl. Re-runs skip already-finished units.

Usage:
    cd /home/aimeeyu/mms_project/scripts
    python run_audio_metamer_comparison.py              # full run
    python run_audio_metamer_comparison.py --limit-stim 2   # smoke test
"""

import sys
import os
from pathlib import Path

# ── Conda env bootstrap ────────────────────────────────────────────────────────
# Use the user's mms env (torch 2.12) which has all required packages;
# fall back to dlatorre's av-speech-8c (torch 2.1, the env used to train the
# new models) if mms is not available.
_ENV_PY = "/home/aimeeyu/.conda/envs/mms/bin/python"
if not Path(_ENV_PY).exists():
    _ENV_PY = "/orcd/data/jhm/001/om2/dlatorre/AudioVisualSpeechDL/conda_envs/av-speech-8c/bin/python"
if Path(_ENV_PY).exists() and Path(sys.executable).resolve() != Path(_ENV_PY).resolve():
    print(f"[bootstrap] re-execing under {_ENV_PY}", flush=True)
    os.execv(_ENV_PY, [_ENV_PY, *sys.argv])

import csv
import json
import math
import time
import argparse
import random
import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal as scipy_signal
from scipy.io import wavfile
import scipy.signal as scisig
import torchaudio

# ── Path setup ─────────────────────────────────────────────────────────────────
REPO_ROOT      = Path(__file__).parent.parent
MODEL_DIR      = Path("/orcd/data/jhm/001/urops/aimee_yu/avsr_audio_metamers")
sys.path.insert(0, str(MODEL_DIR))          # load_models, models.*

from load_models import (
    load_audio_only, load_av_late,
    AUDIO_LAYER_NAMES,                      # ['audioConv', 'audioEncoder.layers.0', ...]
)

# ── Defaults ───────────────────────────────────────────────────────────────────
DATA_ROOT  = Path("/orcd/data/jhm/001/urops/aimee_yu/avsr_eval_subsets")
OUT_ROOT   = Path("/orcd/data/jhm/001/urops/aimee_yu/results/avsr_audio_metamers")
DATASETS   = ["lrw_eval_150", "lrs2_eval_150"]

N_ITERS    = 500
STEP_SIZE  = 1e-2
EPS        = 1e3
INIT       = "noise"
GL_ITERS   = 64
TARGET_SR  = 16_000

# STFT / padding parameters (same as deep_avsr config.py)
STFT_WINDOW          = "hamming"
STFT_WIN_LENGTH      = 0.040
STFT_OVERLAP         = 0.030
MAIN_REQ_INPUT_LENGTH = 145

# Safe filename for a layer name (dots → dashes)
def _layer_tag(name: str) -> str:
    return name.replace(".", "-")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="AO vs AV-Late audio metamer comparison.")
    p.add_argument("--data-root",   default=str(DATA_ROOT))
    p.add_argument("--out-root",    default=str(OUT_ROOT))
    p.add_argument("--datasets",    nargs="+", default=DATASETS)
    p.add_argument("--models",      nargs="+", default=["ao", "av_late"],
                   choices=["ao", "av_late"], help="Which models to run")
    p.add_argument("--layers",      nargs="+", default=AUDIO_LAYER_NAMES,
                   help="Which audio layers to match")
    p.add_argument("--n-iters",     type=int,   default=N_ITERS)
    p.add_argument("--step-size",   type=float, default=STEP_SIZE)
    p.add_argument("--eps",         type=float, default=EPS)
    p.add_argument("--init",        choices=["noise", "ref"], default=INIT)
    p.add_argument("--gl-iters",    type=int,   default=GL_ITERS)
    p.add_argument("--seed",        type=int,   default=0)
    p.add_argument("--limit-stim",  type=int,   default=0,
                   help="Only first N clips per dataset (smoke test)")
    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
# Logging
# ═══════════════════════════════════════════════════════════════════════════════

def log(msg, logfile):
    stamp = datetime.datetime.now().strftime("%H:%M:%S")
    line  = f"[{stamp}] {msg}"
    print(line, flush=True)
    if logfile is not None:
        with open(logfile, "a") as f:
            f.write(line + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
# Feather et al. scale-invariant L2 loss
# ═══════════════════════════════════════════════════════════════════════════════

def metamer_loss(target: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    num = torch.norm((target - current).reshape(target.shape[0], -1), dim=1)
    den = torch.norm(target.reshape(target.shape[0], -1), dim=1).clamp_min(1e-8)
    return (num / den).mean()


# ═══════════════════════════════════════════════════════════════════════════════
# Model wrapper: forward-hook activation capture
# ═══════════════════════════════════════════════════════════════════════════════

class ModelWithHooks(nn.Module):
    """Wraps AudioNet or AVNet; captures activations at named audio layers.

    Supports both model types:
      AudioNet: forward(audioBatch)              where audioBatch is (T, B, F)
      AVNet:    forward((audioBatch, None))       audio-only path
    """

    def __init__(self, model, layer_names: list, model_type: str):
        super().__init__()
        self.model      = model
        self.layer_names = layer_names
        self.model_type  = model_type   # "ao" | "av_late"
        self._acts       = {}
        self._hooks      = []
        self._register_hooks()

    def _get_module(self, name: str) -> nn.Module:
        obj = self.model
        for part in name.split("."):
            obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
        return obj

    def _register_hooks(self):
        for name in self.layer_names:
            mod = self._get_module(name)
            # Capture raw hook output (format varies per layer type, but loss
            # flattens everything so it doesn't matter as long as we're
            # consistent between reference and synthesis passes).
            hook = mod.register_forward_hook(
                lambda _m, _inp, out, n=name: self._acts.__setitem__(n, out)
            )
            self._hooks.append(hook)

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def forward(self, audioBatch: torch.Tensor):
        self._acts = {}
        if self.model_type == "av_late":
            _ = self.model((audioBatch, None))
        else:
            _ = self.model(audioBatch)
        # Return a copy so hooks can be re-used on the next call
        return dict(self._acts)


# ═══════════════════════════════════════════════════════════════════════════════
# STFT preprocessing (same parameters as deep_avsr config.py)
# ═══════════════════════════════════════════════════════════════════════════════

def _stft_params():
    nperseg  = int(TARGET_SR * STFT_WIN_LENGTH)
    noverlap = int(TARGET_SR * STFT_OVERLAP)
    return nperseg, nperseg - noverlap   # (win_length, hop_length)


def prepare_stft(wav_path: Path, device) -> tuple:
    """Read WAV → compute STFT magnitude → pad to model's minimum input length.

    Returns:
        audBatch : (T, 1, 321) float32, on device
        lenBatch : (1,) int, on device   (= T // 4)
    """
    sr, data = wavfile.read(str(wav_path))
    data = data.astype(np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != TARGET_SR:
        g    = math.gcd(sr, TARGET_SR)
        data = scisig.resample_poly(data, TARGET_SR // g, sr // g).astype(np.float32)
        sr   = TARGET_SR

    # Ensure minimum length for STFT
    min_len = int(sr * (STFT_WIN_LENGTH + 3 * (STFT_WIN_LENGTH - STFT_OVERLAP)))
    if len(data) < min_len:
        data = np.pad(data, (0, min_len - len(data)), "constant")

    maxval = np.max(np.abs(data))
    if maxval > 0:
        data = data / maxval

    nperseg  = int(sr * STFT_WIN_LENGTH)
    noverlap = int(sr * STFT_OVERLAP)
    _, _, stftVals = scipy_signal.stft(
        data, sr,
        window   = STFT_WINDOW,
        nperseg  = nperseg,
        noverlap = noverlap,
        boundary = None,
        padded   = False,
    )
    audInp = np.abs(stftVals).T   # (T_stft, F=321)

    # Pad to align to stride-4 boundary
    inpLen = int(np.ceil(len(audInp) / 4))
    lp = int(np.floor((4 * inpLen - len(audInp)) / 2))
    rp = int(np.ceil( (4 * inpLen - len(audInp)) / 2))
    audInp = np.pad(audInp, ((lp, rp), (0, 0)), "constant")

    # Pad to minimum required input length
    if inpLen < MAIN_REQ_INPUT_LENGTH:
        lp2 = int(np.floor((MAIN_REQ_INPUT_LENGTH - inpLen) / 2))
        rp2 = int(np.ceil( (MAIN_REQ_INPUT_LENGTH - inpLen) / 2))
        audInp = np.pad(audInp, ((4 * lp2, 4 * rp2), (0, 0)), "constant")

    inpLen   = int(len(audInp) / 4)
    audBatch = torch.from_numpy(audInp).unsqueeze(1).float().to(device)  # (T, 1, 321)
    lenBatch = torch.tensor([inpLen]).int().to(device)
    return audBatch, lenBatch


def stft_to_wav(stft_mag: torch.Tensor, out_path: Path, gl_iters: int):
    win_len, hop_len = _stft_params()
    mag = stft_mag.detach().cpu().float()
    if mag.dim() == 3:
        mag = mag.squeeze(1)    # (T, F)
    mag = mag.T.unsqueeze(0)    # (1, F, T)
    gl  = torchaudio.transforms.GriffinLim(
        n_fft      = win_len,
        hop_length = hop_len,
        win_length = win_len,
        window_fn  = torch.hann_window,
        n_iter     = gl_iters,
        power      = 1.0,
    )
    wav        = gl(mag).squeeze(0)
    wav        = wav / wav.abs().max().clamp_min(1e-8)
    wav_int16  = (wav.clamp(-1, 1) * 32767).short().numpy()
    wavfile.write(str(out_path), TARGET_SR, wav_int16)


# ═══════════════════════════════════════════════════════════════════════════════
# PGD synthesis
# ═══════════════════════════════════════════════════════════════════════════════

def synthesize(model_wrapper: ModelWithHooks, ref_stft: torch.Tensor,
               layer: str, opt: dict, logfile) -> tuple:
    """PGD on STFT-magnitude space to match activations at `layer`.

    Returns:
        met_stft : (T, 1, F) optimised STFT magnitude
        history  : list of loss values logged every 100 iters
        dist     : final match distance (scalar)
    """
    with torch.no_grad():
        ref_acts = model_wrapper(ref_stft)
    A_ref = ref_acts[layer].detach()

    if opt["init"] == "ref":
        x = ref_stft.clone()
    else:
        rms = ref_stft.pow(2).mean().sqrt().clamp_min(1e-4)
        x   = torch.randn_like(ref_stft).abs() * rms

    history = []
    for it in range(opt["n_iters"]):
        x    = x.detach().requires_grad_(True)
        acts = model_wrapper(x)
        loss = metamer_loss(A_ref, acts[layer])
        loss.backward()

        with torch.no_grad():
            g      = x.grad
            g_norm = g / (g.flatten().norm() + 1e-12)
            x_new  = x - opt["step_size"] * g_norm
            delta  = x_new - ref_stft
            d_norm = delta.flatten().norm()
            if d_norm > opt["eps"]:
                delta = delta * (opt["eps"] / d_norm)
            x = (ref_stft + delta).clamp_min(0.0)

        if it % 100 == 0:
            history.append(loss.item())
            log(f"        iter {it:4d}  loss {loss.item():.4f}", logfile)

    with torch.no_grad():
        final_acts = model_wrapper(x)
        dist       = metamer_loss(A_ref, final_acts[layer]).item()

    return x, history, dist


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    a       = parse_args()
    opt     = {k: getattr(a, k.replace("-", "_")) for k in
               ["n_iters", "step_size", "eps", "init", "gl_iters"]}
    out_root = Path(a.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    logfile       = out_root / "run.log"
    progress_file = out_root / "progress.jsonl"

    # Resume: read already-finished units
    done = set()
    if progress_file.exists():
        with open(progress_file) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    done.add((rec["model"], rec["dataset"], rec["layer"], rec["clip"]))
                except (json.JSONDecodeError, KeyError):
                    continue

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log("=" * 70, logfile)
    log(f"AO vs AV-Late audio metamer run | device={device}", logfile)
    log(f"models={a.models}  datasets={a.datasets}", logfile)
    log(f"layers={a.layers}", logfile)
    log(f"n_iters={a.n_iters}  init={a.init}  gl_iters={a.gl_iters}  seed={a.seed}", logfile)
    log(f"out_root={out_root}", logfile)
    log(f"resuming: {len(done)} units already complete", logfile)
    log("=" * 70, logfile)

    (out_root / "run_config.json").write_text(json.dumps({
        "models":    a.models,
        "datasets":  a.datasets,
        "layers":    a.layers,
        "data_root": a.data_root,
        "out_root":  str(out_root),
        "n_iters":   a.n_iters,
        "step_size": a.step_size,
        "eps":       a.eps,
        "init":      a.init,
        "gl_iters":  a.gl_iters,
        "seed":      a.seed,
        "limit_stim": a.limit_stim,
    }, indent=2))

    # Build clip plan
    plan = []   # (dataset, clip_stem, wav_path)
    for dataset in a.datasets:
        ds_dir = Path(a.data_root) / dataset
        wavs   = sorted((ds_dir / "audio").glob("*.wav"))
        if a.limit_stim > 0:
            wavs = wavs[:a.limit_stim]
        for w in wavs:
            plan.append((dataset, w.stem, w))

    total_units = len(plan) * len(a.models) * len(a.layers)
    log(f"Total work units (clip × model × layer): {total_units}", logfile)

    unit_idx = 0
    t_start  = time.time()

    for model_name in a.models:
        log(f"\n── Loading model: {model_name} ──", logfile)
        raw_model = load_audio_only() if model_name == "ao" else load_av_late()
        raw_model = raw_model.to(device).eval()
        wrapper   = ModelWithHooks(raw_model, a.layers, model_type=model_name)
        log(f"   Loaded {model_name} | {sum(p.numel() for p in raw_model.parameters()):,} params",
            logfile)

        for dataset, stem, wav_path in plan:
            # Prepare STFT once per clip, reuse across layers
            try:
                ref_stft, _lenBatch = prepare_stft(wav_path, device)
            except Exception as e:
                log(f"ERROR preparing {dataset}/{stem}: {e}", logfile)
                continue

            for layer in a.layers:
                unit_idx += 1
                key = (model_name, dataset, layer, stem)
                if key in done:
                    log(f"[{unit_idx}/{total_units}] SKIP {model_name}/{dataset}/{_layer_tag(layer)}/{stem}",
                        logfile)
                    continue

                log(f"[{unit_idx}/{total_units}] {model_name}/{dataset}/{_layer_tag(layer)}/{stem} "
                    f"(T={ref_stft.shape[0]})", logfile)

                # Deterministic-but-unique seed per unit
                local_seed = a.seed + unit_idx
                random.seed(local_seed)
                np.random.seed(local_seed)
                torch.manual_seed(local_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(local_seed)

                t0 = time.time()
                met_stft, history, dist = synthesize(wrapper, ref_stft, layer, opt, logfile)
                elapsed = time.time() - t0

                # Save artefacts
                stim_out = out_root / model_name / dataset / _layer_tag(layer) / stem
                stim_out.mkdir(parents=True, exist_ok=True)
                metamer_wav = stim_out / "metamer_audio.wav"
                stft_to_wav(met_stft, metamer_wav, opt["gl_iters"])
                torch.save(met_stft.cpu(), stim_out / "metamer_stft.pt")
                (stim_out / "match_distance.txt").write_text(f"{layer}\t{dist:.6f}\n")

                log(f"        dist={dist:.4f}  {elapsed:.1f}s  →  {metamer_wav}", logfile)

                rec = {
                    "model": model_name, "dataset": dataset, "layer": layer,
                    "clip": stem, "match_distance": dist,
                    "loss_history": history, "elapsed_sec": round(elapsed, 2),
                    "T_audio": int(ref_stft.shape[0]),
                    "metamer_wav": str(metamer_wav),
                }
                with open(progress_file, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                done.add(key)

            # free GPU memory for this clip
            del ref_stft
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        wrapper.remove_hooks()
        del raw_model, wrapper
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Consolidate to CSV
    write_csv(progress_file, out_root / "comparison.csv")

    total_elapsed = time.time() - t_start
    log(f"DONE. wall time this run: {total_elapsed / 60:.1f} min", logfile)
    log(f"Consolidated CSV: {out_root / 'comparison.csv'}", logfile)


def write_csv(progress_file: Path, csv_path: Path):
    if not progress_file.exists():
        return
    fields = ["model", "dataset", "layer", "clip",
              "match_distance", "elapsed_sec", "T_audio", "metamer_wav"]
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
