"""Generate per-clip AVNet diagnostic plots for the website.

This does not rerun metamer optimization. It loads the saved metamer STFTs,
runs original/metamer pairs through AVNet, and writes one diagnostic PNG per
clip/layer:

    website/diagnostics/<layer>/<stim_folder>/<clip_id>.png

Each diagnostic shows the target-layer activation scatter, original vs metamer.

Usage:
    python generate_clip_diagnostics.py --max-items 10
    python generate_clip_diagnostics.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import run_layer_sweep as sweep


REPO_ROOT = Path(__file__).resolve().parent.parent
WEBSITE_DIR = REPO_ROOT / "website"
DATA_JSON = WEBSITE_DIR / "data.json"
BASE_RESULTS = REPO_ROOT / "model_metamers_pytorch" / "results" / "av_metamers_42_natural"
LAYER_SWEEP = REPO_ROOT / "model_metamers_pytorch" / "results" / "layer_sweep"
DEFAULT_WEIGHTS = sweep.AV_WEIGHTS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate per-clip website diagnostics")
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--out-dir", type=Path, default=WEBSITE_DIR / "diagnostics")
    p.add_argument("--max-items", type=int, default=0, help="Optional smoke-test cap")
    p.add_argument("--sample-points", type=int, default=2500)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def metamer_stft_path(layer: str, stim_id: str, clip_id: str) -> Path:
    if layer == "audioEncoder":
        return BASE_RESULTS / stim_id / clip_id / "metamer_stft.pt"
    return LAYER_SWEEP / layer / stim_id / clip_id / "metamer_stft.pt"


def load_net(weights: str, device: torch.device) -> sweep.AVNet:
    net = sweep.AVNet(
        sweep._cfg["TX_NUM_FEATURES"],
        sweep._cfg["TX_ATTENTION_HEADS"],
        sweep._cfg["TX_NUM_LAYERS"],
        sweep._cfg["PE_MAX_LENGTH"],
        sweep._cfg["AUDIO_FEATURE_SIZE"],
        sweep._cfg["TX_FEEDFORWARD_DIM"],
        sweep._cfg["TX_DROPOUT"],
        sweep._cfg["NUM_CLASSES"],
    )
    net.load_state_dict(torch.load(weights, map_location=device))
    net.eval().to(device)
    return net


def flatten_pair(ref_act: torch.Tensor, met_act: torch.Tensor, sample_points: int) -> tuple[np.ndarray, np.ndarray]:
    ref = ref_act.detach().cpu().float().reshape(-1).numpy()
    met = met_act.detach().cpu().float().reshape(-1).numpy()
    n = min(ref.size, met.size)
    ref, met = ref[:n], met[:n]
    if n > sample_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(n, size=sample_points, replace=False)
        ref, met = ref[idx], met[idx]
    return ref, met


def layer_distances(clip: dict, layers: list[str]) -> list[float | None]:
    vals = []
    for layer in layers:
        info = (clip.get("layers") or {}).get(layer)
        vals.append(None if info is None else info.get("distance"))
    return vals


def make_plot(
    out_path: Path,
    sound: dict,
    clip: dict,
    layer: str,
    layers: list[str],
    ref_vals: np.ndarray,
    met_vals: np.ndarray,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    selected_dist = (clip.get("layers") or {}).get(layer, {}).get("distance")
    corr = np.corrcoef(ref_vals, met_vals)[0, 1] if ref_vals.size > 2 else np.nan

    fig, ax = plt.subplots(figsize=(5.6, 4.2), dpi=150)

    ax.scatter(ref_vals, met_vals, s=3, alpha=0.22, color="#2f5d8c", linewidths=0)
    lo = float(min(ref_vals.min(), met_vals.min()))
    hi = float(max(ref_vals.max(), met_vals.max()))
    if np.isfinite(lo) and np.isfinite(hi) and lo != hi:
        ax.plot([lo, hi], [lo, hi], color="#444", linewidth=0.8, alpha=0.7)
    ax.set_title(f"{layer} activations", fontsize=10)
    ax.set_xlabel("Original activation", fontsize=8)
    ax.set_ylabel("Metamer activation", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.text(
        0.02,
        0.98,
        f"dist={selected_dist:.4f}\nr={corr:.2f}" if selected_dist is not None else f"r={corr:.2f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#ded8cc", "alpha": 0.85},
    )

    fig.suptitle(f"{sound['name']} | {clip['id']}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    data = json.loads(DATA_JSON.read_text())
    layers = data.get("layers", [])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    net = load_net(args.weights, device)
    print(f"Loaded AVNet from {args.weights}")

    made = 0
    skipped = 0
    for sound in data["sounds"]:
        for clip in sound["clips"]:
            wav_path = sweep.STIMULI_DIR / sound["id"] / clip["wav_file"]
            if not wav_path.exists():
                print(f"[warn] missing original: {wav_path}")
                continue
            ref_stft = sweep.prepare_stft(wav_path, device)
            for layer in layers:
                info = (clip.get("layers") or {}).get(layer)
                if not info:
                    continue
                out_path = args.out_dir / layer / sound["id"] / f"{clip['id']}.png"
                if out_path.exists() and not args.overwrite:
                    skipped += 1
                    continue
                met_path = metamer_stft_path(layer, sound["id"], clip["id"])
                if not met_path.exists():
                    print(f"[warn] missing metamer STFT: {met_path}")
                    continue
                met_stft = torch.load(met_path, map_location=device).to(device)
                with torch.no_grad():
                    ref_act = sweep.get_activations(net, ref_stft, layer)
                    met_act = sweep.get_activations(net, met_stft, layer)
                ref_vals, met_vals = flatten_pair(ref_act, met_act, args.sample_points)
                make_plot(out_path, sound, clip, layer, layers, ref_vals, met_vals)
                made += 1
                if made % 25 == 0:
                    print(f"[progress] wrote {made} diagnostics")
                if args.max_items and made >= args.max_items:
                    print(f"[done] wrote {made}, skipped {skipped}")
                    return

    print(f"[done] wrote {made}, skipped {skipped}")


if __name__ == "__main__":
    main()
