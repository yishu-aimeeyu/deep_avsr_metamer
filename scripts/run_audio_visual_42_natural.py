"""
Run the Deep AVSR audio-visual model in audio-only (AO) mode on the 42 MUSHRA
natural sounds. No video is available for these stimuli, so the video branch
receives None — AVNet handles this gracefully (jointBatch = audioBatch).

Usage:
    cd /home/aimeeyu/mms_project/scripts
    python3 run_audio_visual_42_natural.py
"""

import sys
import os

AV_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                      "model_metamers_pytorch", "deep_avsr", "audio_visual")
sys.path.insert(0, AV_DIR)

import csv
import math
import torch
import numpy as np
from pathlib import Path
from scipy import signal
from scipy.io import wavfile
import scipy.signal as scisig

from config import args
from models.av_net import AVNet
from utils.decoders import ctc_greedy_decode

# ── Paths ────────────────────────────────────────────────────────────────────
AV_WEIGHTS   = "/orcd/data/jhm/001/urops/aimee_yu/deep_avsr_weights/DeepAVSR_Weights/audio-visual.pt"
STIMULI_DIR  = Path("/orcd/data/jhm/001/urops/aimee_yu/stimuli/MUSHRA_42_NATURAL")
OUT_CSV      = Path("/orcd/data/jhm/001/urops/aimee_yu/results/audio_visual_ao_42_natural_predictions.csv")

TARGET_SR = 16_000


# ── Audio preparation (same logic as run_audio_only_42_natural.py) ───────────

def prepare_audio(wav_path: Path, reqInpLen: int, audioParams: dict):
    """Read WAV, mono-mix, resample to 16 kHz, compute STFT mag, return (T,F) tensor."""
    sr, data = wavfile.read(str(wav_path))
    data = data.astype(np.float32)

    if data.ndim == 2:
        data = data.mean(axis=1)

    if sr != TARGET_SR:
        g = math.gcd(sr, TARGET_SR)
        data = scisig.resample_poly(data, TARGET_SR // g, sr // g).astype(np.float32)
        sr = TARGET_SR

    stftWinLen  = audioParams["stftWinLen"]
    stftOverlap = audioParams["stftOverlap"]
    min_len = int(sr * (stftWinLen + 3 * (stftWinLen - stftOverlap)))
    if len(data) < min_len:
        data = np.pad(data, (0, min_len - len(data)), "constant")

    maxval = np.max(np.abs(data))
    if maxval > 0:
        data = data / maxval

    nperseg  = int(sr * stftWinLen)
    noverlap = int(sr * stftOverlap)
    _, _, stftVals = signal.stft(
        data, sr,
        window=audioParams["stftWindow"],
        nperseg=nperseg, noverlap=noverlap,
        boundary=None, padded=False,
    )
    audInp = np.abs(stftVals).T   # (T_stft, F)

    # Pad to multiple of 4 so audioConv(kernel=4,stride=4) works cleanly
    inpLen = int(np.ceil(len(audInp) / 4))
    lp = int(np.floor((4 * inpLen - len(audInp)) / 2))
    rp = int(np.ceil( (4 * inpLen - len(audInp)) / 2))
    audInp = np.pad(audInp, ((lp, rp), (0, 0)), "constant")

    if inpLen < reqInpLen:
        lp2 = int(np.floor((reqInpLen - inpLen) / 2))
        rp2 = int(np.ceil( (reqInpLen - inpLen) / 2))
        audInp = np.pad(audInp, ((4 * lp2, 4 * rp2), (0, 0)), "constant")

    inpLen = int(len(audInp) / 4)
    return torch.from_numpy(audInp), torch.tensor(inpLen)


# ── Model setup ──────────────────────────────────────────────────────────────

def load_model(device):
    model = AVNet(
        args["TX_NUM_FEATURES"],
        args["TX_ATTENTION_HEADS"],
        args["TX_NUM_LAYERS"],
        args["PE_MAX_LENGTH"],
        args["AUDIO_FEATURE_SIZE"],
        args["TX_FEEDFORWARD_DIM"],
        args["TX_DROPOUT"],
        args["NUM_CLASSES"],
    )
    model.load_state_dict(torch.load(AV_WEIGHTS, map_location=device))
    model.eval()
    model.to(device)
    print(f"Loaded AV model from {AV_WEIGHTS}")
    return model


def predict_wav(model, wav_path: Path, device) -> str:
    audioParams = {
        "stftWindow": args["STFT_WINDOW"],
        "stftWinLen": args["STFT_WIN_LENGTH"],
        "stftOverlap": args["STFT_OVERLAP"],
    }
    audInp, inpLen = prepare_audio(wav_path, args["MAIN_REQ_INPUT_LENGTH"], audioParams)

    # AVNet expects (T, B, F) — add batch dim
    audBatch = audInp.unsqueeze(1).float().to(device)   # (T, 1, F)
    lenBatch = inpLen.unsqueeze(0).int().to(device)      # (1,)

    with torch.no_grad():
        outputBatch = model((audBatch, None))   # AO mode: no video

    predBatch, _ = ctc_greedy_decode(outputBatch, lenBatch, args["CHAR_TO_INDEX"]["<EOS>"])
    pred = predBatch[:][:-1]
    return "".join([args["INDEX_TO_CHAR"][ix] for ix in pred.tolist()])


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = load_model(device)

    stim_dirs = sorted(
        [d for d in STIMULI_DIR.iterdir() if d.is_dir()],
        key=lambda d: int(d.name.split("_")[0]),
    )
    print(f"Found {len(stim_dirs)} stimulus folders\n")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for stim_dir in stim_dirs:
        for wav_path in sorted(stim_dir.glob("*.wav")):
            try:
                pred = predict_wav(model, wav_path, device)
            except Exception as e:
                pred = f"ERROR: {e}"
            print(f"  {wav_path.name}  →  {pred!r}")
            rows.append({
                "stim_folder": stim_dir.name,
                "wav_file":    wav_path.name,
                "prediction":  pred,
            })

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["stim_folder", "wav_file", "prediction"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} predictions → {OUT_CSV}")


if __name__ == "__main__":
    main()
