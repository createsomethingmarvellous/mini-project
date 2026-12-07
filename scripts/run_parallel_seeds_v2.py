"""
Multi-GPU Parallel Seed Runner for Clean FP32 Model B (Standalone).

Uses all available GPUs cleanly without DataParallel sync overhead:
  - On 2+ GPUs (e.g. Kaggle 2x T4): runs 2 seeds concurrently (1 GPU per seed),
    and immediately launches the 3rd seed as soon as either GPU finishes.
  - On 1 GPU (e.g. Colab T4): runs seeds sequentially.
  - Auto-resumes from existing last_checkpoint.pth (preserving prior progress).
  - Runs eval_model_v2.py automatically as each seed finishes.

Usage:
    python scripts/run_parallel_seeds_v2.py
    python scripts/run_parallel_seeds_v2.py --seeds 123 42 2024 --batch-size 24 --workers 2
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import config


def tail_log(log_path: Path) -> str:
    if not log_path.exists():
        return "epoch 000 running..."
    lines = [l.strip() for l in log_path.read_text().splitlines() if l.strip()]
    return lines[-1] if lines else "epoch 000 running..."


def main():
    parser = argparse.ArgumentParser(description="Run 3 seeds across available GPUs in parallel")
    parser.add_argument("--seeds", nargs="+", type=int, default=[123, 42, 2024])
    parser.add_argument("--out-tag", type=str, default="B_fp32")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=2,
                        help="DataLoader workers per GPU process (2/GPU = 4 total on Kaggle)")
    parser.add_argument("--dev-every", type=int, default=5)
    args = parser.parse_args()

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        sys.exit("ERROR: No GPU detected.")

    # Note: 3 processes on 2 T4 GPUs causes CPU/RAM contention (30 GB RAM, 4 cores),
    # so we run max 1 process per physical GPU and auto-queue the 3rd seed.
    max_concurrent = min(num_gpus, len(args.seeds))
    workers_per_proc = args.workers if max_concurrent > 1 else config.NUM_WORKERS

    print("=" * 70)
    print(f"Parallel FP32 Runner | GPUs: {num_gpus} | Concurrent slots: {max_concurrent}")
    print(f"Seeds queue: {args.seeds} | Batch/GPU: {args.batch_size} | Workers/GPU: {workers_per_proc}")
    print("=" * 70)

    pending = list(args.seeds)
    active = {}  # gpu_id -> (seed, Popen, log_file_handle)
    finished = []

    def launch_next(gpu_id: int):
        if not pending:
            return
        seed = pending.pop(0)
        run_dir = config.CHECKPOINT_DIR / f"{args.out_tag}_seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        console_log = run_dir / "console.log"
        lf = open(console_log, "a")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        train_cmd = (
            f'"{sys.executable}" scripts/train_model_v2_fp32.py '
            f'--seed {seed} --out-tag {args.out_tag} '
            f'--batch-size {args.batch_size} --workers {workers_per_proc} --dev-every {args.dev_every} '
            f'&& "{sys.executable}" scripts/eval_model_v2.py --seed {seed} --tag {args.out_tag}'
        )
        proc = subprocess.Popen(
            train_cmd,
            shell=True,
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
        active[gpu_id] = (seed, proc, lf)
        print(f"[GPU {gpu_id}] Launched Seed {seed} (train + eval). Log: {console_log}")

    for gid in range(max_concurrent):
        launch_next(gid)

    last_status = 0.0
    try:
        while active:
            time.sleep(5)
            for gid in list(active.keys()):
                seed, proc, lf = active[gid]
                ret = proc.poll()
                if ret is not None:
                    lf.close()
                    del active[gid]
                    status_str = "SUCCESS" if ret == 0 else f"FAILED (code {ret})"
                    print(f"\n[GPU {gid}] Seed {seed} finished -> {status_str}")
                    finished.append((seed, ret))
                    launch_next(gid)

            if active and (time.time() - last_status >= 60):
                last_status = time.time()
                print(f"\n--- Status Check ({time.strftime('%H:%M:%S')}) ---")
                for gid, (seed, _, _) in sorted(active.items()):
                    log_txt = config.CHECKPOINT_DIR / f"{args.out_tag}_seed{seed}" / "log.txt"
                    print(f"  [GPU {gid} | Seed {seed}] {tail_log(log_txt)}")
                if pending:
                    print(f"  Queued next: {pending}")
    except KeyboardInterrupt:
        print("\nInterrupted! Terminating child GPU processes cleanly...")
        for gid, (seed, proc, lf) in active.items():
            proc.terminate()
            lf.close()
        sys.exit(1)

    print("\n" + "=" * 70)
    print("All queued seeds finished:")
    for seed, ret in finished:
        print(f"  Seed {seed}: {'OK' if ret == 0 else f'Exit {ret}'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
