"""
Clean FP32 Evaluation Script for Retrained Model B (Standalone - leaves run_eval.py untouched).

Differences from run_eval.py:
  1. Scores strictly in FP32 (no autocast) for maximum numerical stability.
  2. Requires swa.pth explicitly (no silent fallback unless --allow-best-dev is passed).
  3. Writes scores separately to scores/<out_tag>_seed<seed>/ so existing scores are untouched.

Usage:
    python scripts/eval_model_v2.py --seed 123
    python scripts/eval_model_v2.py --seed 123 --conditions clean clean_subset noisy_snr0 noisy_snr10 noisy_snr20
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import config
import common
from common import protocol_path, read_eval_subset, read_protocol, split_dir
import aasist_bridge as ab


def score_fp32(model, loader, rows, out_path: Path, device: str) -> float:
    model.eval()
    scores = []
    with torch.no_grad():
        for batch_x, _ in tqdm(loader, desc="scoring FP32", unit="batch", mininterval=10):
            _, out = model(batch_x.to(device))
            scores.extend(out[:, 1].cpu().numpy().ravel().tolist())
    assert len(scores) == len(rows)
    scores_arr = np.array(scores, dtype=np.float64)
    if np.isnan(scores_arr).any():
        raise RuntimeError(f"NaN scores detected during FP32 evaluation for {out_path.name}!")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for row, sc in zip(rows, scores_arr):
            f.write(f"{row[1]} {row[3]} {row[4]} {sc}\n")
    return ab.eer_from_rows(rows, scores_arr)


def main():
    parser = argparse.ArgumentParser(description="Clean FP32 Evaluation for Retrained Model B")
    parser.add_argument("--seed", type=int, choices=config.SEEDS, required=True)
    parser.add_argument("--tag", type=str, default="B_fp32",
                        help="Checkpoint & score prefix (default: B_fp32)")
    parser.add_argument("--allow-best-dev", action="store_true",
                        help="Allow best_dev.pth if swa.pth does not exist yet")
    parser.add_argument("--conditions", nargs="+", default=None,
                        help="Optional subset of conditions to score")
    args = parser.parse_args()

    full_tag = f"{args.tag}_seed{args.seed}"
    ckpt_dir = config.CHECKPOINT_DIR / full_tag
    weights = ckpt_dir / "swa.pth"
    if not weights.exists():
        if args.allow_best_dev and (ckpt_dir / "best_dev.pth").exists():
            weights = ckpt_dir / "best_dev.pth"
            print(f"Using best_dev.pth (--allow-best-dev set): {weights}")
        else:
            sys.exit(f"ERROR: swa.pth not found at {weights}. Finish training first.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    conf = ab.load_aasist_config()
    model = ab.build_model(conf["model_config"], device)
    try:
        state = torch.load(weights, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(weights, map_location=device)
    model.load_state_dict(state)
    print(f"Loaded FP32 weights: {weights}")

    full_rows = read_protocol(protocol_path("eval"))
    sub_rows = read_eval_subset()
    all_conditions = [
        ("clean", full_rows, split_dir("eval")),
        ("clean_subset", sub_rows, split_dir("eval")),
    ]
    for snr in config.TEST_SNRS:
        all_conditions.append((f"noisy_snr{snr}", sub_rows, config.EVAL_NOISY_DIR / f"snr{snr}"))
    for enh in config.ENHANCERS:
        for snr in config.TEST_SNRS:
            all_conditions.append((f"{enh}_snr{snr}", sub_rows, config.EVAL_ENHANCED_DIR / enh / f"snr{snr}"))

    if args.conditions:
        wanted = set(args.conditions)
        all_conditions = [c for c in all_conditions if c[0] in wanted]

    out_dir = config.SCORE_DIR / full_tag
    print(f"Writing scores to: {out_dir}")
    for name, rows, audio_dir in all_conditions:
        out_txt = out_dir / f"{name}.txt"
        if out_txt.exists():
            print(f"  {name:16s} already scored -> skipping")
            continue
        if not audio_dir.exists():
            print(f"  {name:16s} audio folder missing ({audio_dir}) -> skipping")
            continue
        loader = ab.eval_loader(rows, audio_dir)
        eer = score_fp32(model, loader, rows, out_txt, device)
        print(f"  {name:16s} EER = {eer:.3f}%   ({len(rows)} files)")


if __name__ == "__main__":
    main()
