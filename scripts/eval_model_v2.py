"""
Clean FP32 Evaluation Script for Retrained Model B (Standalone - leaves run_eval.py untouched).

Uses exact config.SCORES_DIR and common.condition_dir / eval_rows_for helpers.
Scores strictly in FP32 and requires swa.pth explicitly (no silent fallback unless --allow-best-dev).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import config
from common import condition_dir, eval_rows_for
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
    parser.add_argument("--tag", type=str, default="B_fp32")
    parser.add_argument("--allow-best-dev", action="store_true")
    parser.add_argument("--conditions", nargs="+", default=config.eval_conditions())
    parser.add_argument("--overwrite", action="store_true")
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

    out_dir = config.SCORES_DIR / full_tag
    print(f"Writing scores to: {out_dir}")
    for name in args.conditions:
        out_txt = out_dir / f"{name}.txt"
        if out_txt.exists() and not args.overwrite:
            print(f"  {name:16s} already scored -> skipping")
            continue
        audio_dir = condition_dir(name)
        if not audio_dir.exists():
            print(f"  {name:16s} audio folder missing ({audio_dir}) -> skipping")
            continue
        rows = eval_rows_for(name)
        loader = ab.eval_loader(rows, audio_dir, batch_size=max(64, config.EVAL_BATCH_SIZE))
        eer = score_fp32(model, loader, rows, out_txt, device)
        print(f"  {name:16s} EER = {eer:.3f}%   ({len(rows)} files)")


if __name__ == "__main__":
    main()
