"""
Visualise the 42-stimulus AVNet metamer run.

Produces  model_metamers_pytorch/results/av_metamers_42_natural/figures/
  figure_1_pca.png        — PCA of audioEncoder activations (originals vs metamers)
  figure_2_distances.png  — match-distance distribution by stimulus category
  figure_3_paired.png     — per-pair original-activation norm vs match distance

Usage:
    cd /home/aimeeyu/mms_project/scripts
    python3 visualize_av_metamers.py
"""

import sys, os, math, csv
from pathlib import Path

_MMS_PY = "/home/aimeeyu/.conda/envs/mms/bin/python"
if Path(_MMS_PY).exists() and Path(sys.executable).resolve() != Path(_MMS_PY).resolve():
    os.execv(_MMS_PY, [_MMS_PY, *sys.argv])

import numpy as np
import torch
import torch.nn.functional as Fn
from scipy import signal as scipy_signal
from scipy.io import wavfile
import scipy.signal as scisig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.decomposition import PCA

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT   = Path(__file__).parent.parent
AV_DIR      = REPO_ROOT / "model_metamers_pytorch" / "deep_avsr" / "audio_visual"
RESULTS_DIR = REPO_ROOT / "model_metamers_pytorch" / "results" / "av_metamers_42_natural"
FIGURES_DIR = RESULTS_DIR / "figures"
sys.path.insert(0, str(AV_DIR))
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

AV_WEIGHTS = "/orcd/data/jhm/001/urops/aimee_yu/deep_avsr_weights/DeepAVSR_Weights/audio-visual.pt"

from config import args as _cfg
from models.av_net import AVNet

TARGET_SR = 16_000

# ── Category labels ────────────────────────────────────────────────────────────
# Map stimulus name keywords → display category
CATEGORY_MAP = {
    "speech": [
        "man_speaking", "woman_speaking", "spanish", "french", "italian",
        "german", "hindi", "russian", "english_vocal", "spanish_vocal",
    ],
    "music": [
        "saxophone", "violin", "piano", "jazz", "bluegrass", "orchestra",
        "guitar", "cello", "country", "latin", "contemporary", "band",
        "rap", "chimes",
    ],
}
CATEGORY_COLORS = {
    "speech":  "#2196F3",   # blue
    "music":   "#FF9800",   # orange
    "env":     "#4CAF50",   # green
}
CATEGORY_LABELS = {
    "speech": "Speech",
    "music":  "Music",
    "env":    "Environmental",
}


def categorise(stim_folder: str) -> str:
    name = stim_folder.lower()
    for cat, keywords in CATEGORY_MAP.items():
        if any(k in name for k in keywords):
            return cat
    return "env"


# ── AVNet wrapper ──────────────────────────────────────────────────────────────
class AVNetWithLatent(torch.nn.Module):
    def __init__(self, avnet):
        super().__init__()
        self.net = avnet

    def forward(self, audBatch, with_latent=False):
        x = audBatch.transpose(0, 1).transpose(1, 2)
        x = self.net.audioConv(x)
        x = x.transpose(1, 2).transpose(0, 1)
        x = self.net.positionalEncoding(x)
        encoded = self.net.audioEncoder(x)
        joint = self.net.jointDecoder(encoded)
        joint = joint.transpose(0, 1).transpose(1, 2)
        joint = self.net.outputConv(joint)
        joint = joint.transpose(1, 2).transpose(0, 1)
        output = Fn.log_softmax(joint, dim=2)
        if with_latent:
            return output, {"audioEncoder": encoded}
        return output


def load_model(device):
    avnet = AVNet(
        _cfg["TX_NUM_FEATURES"], _cfg["TX_ATTENTION_HEADS"], _cfg["TX_NUM_LAYERS"],
        _cfg["PE_MAX_LENGTH"], _cfg["AUDIO_FEATURE_SIZE"], _cfg["TX_FEEDFORWARD_DIM"],
        _cfg["TX_DROPOUT"], _cfg["NUM_CLASSES"],
    )
    avnet.load_state_dict(torch.load(AV_WEIGHTS, map_location=device))
    avnet.eval().to(device)
    return AVNetWithLatent(avnet)


def prepare_stft(wav_path, device):
    sr, data = wavfile.read(str(wav_path))
    data = data.astype(np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(sr, TARGET_SR)
        data = scisig.resample_poly(data, TARGET_SR // g, sr // g).astype(np.float32)
        sr = TARGET_SR
    win_s, ovl_s = _cfg["STFT_WIN_LENGTH"], _cfg["STFT_OVERLAP"]
    min_len = int(sr * (win_s + 3 * (win_s - ovl_s)))
    if len(data) < min_len:
        data = np.pad(data, (0, min_len - len(data)))
    maxval = np.max(np.abs(data))
    if maxval > 0:
        data /= maxval
    nperseg = int(sr * win_s)
    noverlap = int(sr * ovl_s)
    _, _, stftVals = scipy_signal.stft(data, sr, window=_cfg["STFT_WINDOW"],
                                        nperseg=nperseg, noverlap=noverlap,
                                        boundary=None, padded=False)
    audInp = np.abs(stftVals).T
    reqInpLen = _cfg["MAIN_REQ_INPUT_LENGTH"]
    inpLen = int(np.ceil(len(audInp) / 4))
    lp = int(np.floor((4 * inpLen - len(audInp)) / 2))
    rp = int(np.ceil( (4 * inpLen - len(audInp)) / 2))
    audInp = np.pad(audInp, ((lp, rp), (0, 0)))
    if inpLen < reqInpLen:
        lp2 = int(np.floor((reqInpLen - inpLen) / 2))
        rp2 = int(np.ceil( (reqInpLen - inpLen) / 2))
        audInp = np.pad(audInp, ((4 * lp2, 4 * rp2), (0, 0)))
    return torch.from_numpy(audInp).unsqueeze(1).float().to(device)


def get_activation(model, wav_path, device):
    """Return mean-pooled audioEncoder activation as a 1-D numpy vector."""
    stft = prepare_stft(wav_path, device)
    with torch.no_grad():
        _, acts = model(stft, with_latent=True)
    # (T', 1, 512) → mean over time → (512,)
    return acts["audioEncoder"].squeeze(1).mean(0).cpu().numpy()


# ── Collect activations ────────────────────────────────────────────────────────
def collect_all(model, device):
    rows = list(csv.DictReader(open(RESULTS_DIR / "comparison.csv")))
    records = []
    for i, row in enumerate(rows):
        stim_folder = row["stim_folder"]
        orig_wav    = (RESULTS_DIR.parent.parent / "stimuli" / "MUSHRA_42_NATURAL"
                       / stim_folder / row["wav_file"])
        met_wav     = Path(row["metamer_wav"])
        cat         = categorise(stim_folder)

        print(f"  [{i+1}/{len(rows)}] {row['wav_file']} ({cat})", end="", flush=True)
        orig_act = get_activation(model, orig_wav, device)
        met_act  = get_activation(model, met_wav,  device)
        dist     = float(row["match_distance"])
        print(f"  dist={dist:.3f}")

        records.append({
            "label":    row["wav_file"].replace(".wav", ""),
            "stim":     stim_folder,
            "cat":      cat,
            "dist":     dist,
            "orig_act": orig_act,
            "met_act":  met_act,
        })
    return records


# ── Figure 1 — PCA ────────────────────────────────────────────────────────────
def plot_pca(records, out_path):
    all_vecs = np.stack(
        [r["orig_act"] for r in records] + [r["met_act"] for r in records]
    )
    pca = PCA(n_components=2, random_state=0)
    coords = pca.fit_transform(all_vecs)
    n = len(records)
    orig_xy = coords[:n]
    met_xy  = coords[n:]

    fig, ax = plt.subplots(figsize=(9, 7))
    for i, r in enumerate(records):
        c = CATEGORY_COLORS[r["cat"]]
        ox, oy = orig_xy[i]
        mx, my = met_xy[i]
        ax.plot([ox, mx], [oy, my], color=c, alpha=0.25, lw=0.8, zorder=1)
        ax.scatter(ox, oy, c=c, s=60, marker="o", zorder=3,
                   edgecolors="white", linewidths=0.5)
        ax.scatter(mx, my, c=c, s=45, marker="X", zorder=2,
                   edgecolors="white", linewidths=0.5, alpha=0.8)

    # Legend
    handles = []
    for cat, color in CATEGORY_COLORS.items():
        handles.append(mpatches.Patch(facecolor=color, label=CATEGORY_LABELS[cat]))
    handles += [
        plt.Line2D([0], [0], marker="o", color="grey", markersize=8,
                   linestyle="None", label="Original"),
        plt.Line2D([0], [0], marker="X", color="grey", markersize=8,
                   linestyle="None", label="Metamer"),
    ]
    ax.legend(handles=handles, loc="upper right", framealpha=0.9)

    var = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({var[0]:.1f}% variance)", fontsize=12)
    ax.set_ylabel(f"PC2 ({var[1]:.1f}% variance)", fontsize=12)
    ax.set_title(
        "PCA of AVNet audioEncoder activations\n"
        "○ = original  ✕ = metamer  (lines connect matched pairs)",
        fontsize=13,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


# ── Figure 2 — Match distance by category ─────────────────────────────────────
def plot_distances(records, out_path):
    cats = ["env", "music", "speech"]
    data_by_cat = {c: [r["dist"] for r in records if r["cat"] == c] for c in cats}

    fig, ax = plt.subplots(figsize=(7, 5))
    positions = np.arange(len(cats))
    bar_w = 0.5

    for i, cat in enumerate(cats):
        dists = data_by_cat[cat]
        mean  = np.mean(dists)
        se    = np.std(dists, ddof=1) / np.sqrt(len(dists))
        color = CATEGORY_COLORS[cat]
        ax.bar(i, mean, bar_w, color=color, alpha=0.7, zorder=2)
        ax.errorbar(i, mean, se, fmt="none", color="black", capsize=5, zorder=4)
        # Individual points with jitter
        jitter = np.random.default_rng(42).uniform(-0.18, 0.18, len(dists))
        ax.scatter(i + jitter, dists, c=color, s=25, zorder=3,
                   edgecolors="white", linewidths=0.4, alpha=0.75)

    ax.set_xticks(positions)
    ax.set_xticklabels([CATEGORY_LABELS[c] for c in cats], fontsize=12)
    ax.set_ylabel("Match distance  ‖A_ref − A_met‖₂ / ‖A_ref‖₂", fontsize=11)
    ax.set_title(
        "Activation match distance after 500-iter PGD\n"
        "AVNet audioEncoder  —  lower = model can't distinguish original from metamer",
        fontsize=12,
    )
    ax.set_ylim(0, None)
    ax.spines[["top", "right"]].set_visible(False)
    for i, cat in enumerate(cats):
        n = len(data_by_cat[cat])
        ax.text(i, ax.get_ylim()[1] * 0.02, f"n={n}", ha="center",
                fontsize=9, color="black")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


# ── Figure 3 — Pair-level scatter: norm vs distance ───────────────────────────
def plot_paired_scatter(records, out_path):
    """
    x-axis: L2 norm of the reference encoder activation (how 'active' the
            model is for this stimulus)
    y-axis: match distance (how hard it was to match)
    Coloured by category.

    Intuition: if the model barely activates (norm ≈ 0), PGD trivially wins;
    if the model has a strongly structured response (high norm, speech),
    PGD has to work harder.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in records:
        norm = float(np.linalg.norm(r["orig_act"]))
        ax.scatter(norm, r["dist"], c=CATEGORY_COLORS[r["cat"]],
                   s=40, edgecolors="white", linewidths=0.4, alpha=0.8, zorder=2)

    handles = [mpatches.Patch(facecolor=CATEGORY_COLORS[c], label=CATEGORY_LABELS[c])
               for c in ["env", "music", "speech"]]
    ax.legend(handles=handles, framealpha=0.9)
    ax.set_xlabel("L2 norm of reference audioEncoder activation", fontsize=11)
    ax.set_ylabel("Match distance", fontsize=11)
    ax.set_title(
        "Match difficulty vs. encoder response strength\n"
        "Each point = one 3-second stimulus clip",
        fontsize=12,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model = load_model(device)

    print("\nCollecting activations for all 126 original + metamer pairs …")
    records = collect_all(model, device)

    print("\nGenerating figures …")
    plot_pca(records,            FIGURES_DIR / "figure_1_pca.png")
    plot_distances(records,      FIGURES_DIR / "figure_2_distances.png")
    plot_paired_scatter(records, FIGURES_DIR / "figure_3_norm_vs_distance.png")

    print(f"\nAll figures saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
