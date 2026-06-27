"""
Run the Deep AVSR audio-only model on the 42 MUSHRA natural sounds.
Processes all WAV splits per stimulus, writes predictions to a CSV.

Usage:
    cd /home/aimeeyu/mms_project/scripts
    source .venv/bin/activate
    python run_audio_only_42_natural.py
"""

import sys
import os

# Add the audio_only directory to path so its imports resolve
AUDIO_ONLY_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              "model_metamers_pytorch", "deep_avsr", "audio_only")
sys.path.insert(0, AUDIO_ONLY_DIR)

import csv
import math
import tempfile
import torch
import numpy as np
from pathlib import Path
from scipy import signal
from scipy.io import wavfile
import scipy.signal as scisig

from config import args
from models.audio_net import AudioNet
from data.utils import collate_fn  # noqa: prepare_main_input not used (we handle resampling ourselves)
from utils.decoders import ctc_greedy_decode

TARGET_SR = 16_000  # model expects 16 kHz mono


def prepare_audio(wav_path: Path, reqInpLen: int, charToIx: dict, audioParams: dict):
    """Like prepare_main_input but handles stereo + arbitrary sample rates."""
    sr, data = wavfile.read(str(wav_path))
    data = data.astype(np.float32)

    # Stereo → mono
    if data.ndim == 2:
        data = data.mean(axis=1)

    # Resample to 16 kHz if needed
    if sr != TARGET_SR:
        g = math.gcd(sr, TARGET_SR)
        data = scisig.resample_poly(data, TARGET_SR // g, sr // g).astype(np.float32)
        sr = TARGET_SR

    # Ensure minimum length for STFT
    stftWinLen = audioParams["stftWinLen"]
    stftOverlap = audioParams["stftOverlap"]
    min_len = int(sr * (stftWinLen + 3 * (stftWinLen - stftOverlap)))
    if len(data) < min_len:
        data = np.pad(data, (0, min_len - len(data)), "constant")

    # Normalise
    maxval = np.max(np.abs(data))
    if maxval > 0:
        data = data / maxval

    nperseg = int(sr * stftWinLen)
    noverlap = int(sr * stftOverlap)
    _, _, stftVals = signal.stft(
        data, sr,
        window=audioParams["stftWindow"],
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False,
    )
    inp = np.abs(stftVals).T   # (time, freq)

    # Pad to multiple of 4
    inpLen = int(np.ceil(len(inp) / 4))
    lp = int(np.floor((4 * inpLen - len(inp)) / 2))
    rp = int(np.ceil((4 * inpLen - len(inp)) / 2))
    inp = np.pad(inp, ((lp, rp), (0, 0)), "constant")

    # Ensure >= reqInpLen
    if inpLen < reqInpLen:
        lp2 = int(np.floor((reqInpLen - inpLen) / 2))
        rp2 = int(np.ceil((reqInpLen - inpLen) / 2))
        inp = np.pad(inp, ((4 * lp2, 4 * rp2), (0, 0)), "constant")

    inpLen = int(len(inp) / 4)
    inp = torch.from_numpy(inp)
    inpLen = torch.tensor(inpLen)
    return inp, None, inpLen, None

# ── Paths ────────────────────────────────────────────────────────────────────
WEIGHTS = "/orcd/data/jhm/001/urops/aimee_yu/deep_avsr_weights/DeepAVSR_Weights/audio-only.pt"
STIMULI_DIR = Path("/orcd/data/jhm/001/urops/aimee_yu/stimuli/MUSHRA_42_NATURAL")
OUT_CSV = Path("/orcd/data/jhm/001/urops/aimee_yu/results/audio_only_42_natural_predictions.csv")

# ── Model setup ──────────────────────────────────────────────────────────────
def load_model(device):
    model = AudioNet(
        args["TX_NUM_FEATURES"],
        args["TX_ATTENTION_HEADS"],
        args["TX_NUM_LAYERS"],
        args["PE_MAX_LENGTH"],
        args["AUDIO_FEATURE_SIZE"],
        args["TX_FEEDFORWARD_DIM"],
        args["TX_DROPOUT"],
        args["NUM_CLASSES"],
    )
    state = torch.load(WEIGHTS, map_location=device)
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    print(f"Loaded model from {WEIGHTS}")
    return model


def predict_wav(model, wav_path: Path, device) -> str:
    """Return greedy CTC prediction string for a single WAV file."""
    audioParams = {
        "stftWindow": args["STFT_WINDOW"],
        "stftWinLen": args["STFT_WIN_LENGTH"],
        "stftOverlap": args["STFT_OVERLAP"],
    }
    inp, _, inpLen, _ = prepare_audio(
        wav_path,
        args["MAIN_REQ_INPUT_LENGTH"],
        args["CHAR_TO_INDEX"],
        audioParams,
    )
    inputBatch, _, inputLenBatch, _ = collate_fn([(inp, None, inpLen, None)])
    inputBatch = inputBatch.float().to(device)
    inputLenBatch = inputLenBatch.int().to(device)

    with torch.no_grad():
        outputBatch = model(inputBatch)

    predictionBatch, _ = ctc_greedy_decode(
        outputBatch, inputLenBatch, args["CHAR_TO_INDEX"]["<EOS>"]
    )
    pred = predictionBatch[:][:-1]   # strip <EOS>
    return "".join([args["INDEX_TO_CHAR"][ix] for ix in pred.tolist()])


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = load_model(device)

    # Collect and sort stimulus folders by numeric prefix
    stim_dirs = sorted(
        [d for d in STIMULI_DIR.iterdir() if d.is_dir()],
        key=lambda d: int(d.name.split("_")[0]),
    )
    print(f"Found {len(stim_dirs)} stimulus folders\n")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for stim_dir in stim_dirs:
        wav_files = sorted(stim_dir.glob("*.wav"))
        for wav_path in wav_files:
            try:
                pred = predict_wav(model, wav_path, device)
            except Exception as e:
                pred = f"ERROR: {e}"
            print(f"  {wav_path.name}  →  {pred!r}")
            rows.append({
                "stim_folder": stim_dir.name,
                "wav_file": wav_path.name,
                "prediction": pred,
            })

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["stim_folder", "wav_file", "prediction"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} predictions → {OUT_CSV}")


if __name__ == "__main__":
    main()
