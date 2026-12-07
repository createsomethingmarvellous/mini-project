"""
Multi-GPU Parallel Seed Runner for Clean FP32 Model B (Standalone).

Features:
  - Runs 2 seeds concurrently (1 physical GPU per seed, zero DataParallel overhead),
    and auto-queues the 3rd seed as soon as either GPU finishes.
  - Shows real batch-level tqdm progress + last finished epoch without infinite spam.
  - Saves checkpoints every 5 minutes and auto-creates a backup zip before session
    timeout (--max-hours 11.3 on Kaggle).

Usage:
    python scripts/run_parallel_seeds_v2.py
    python scripts/run_parallel_seeds_v2.py --seeds 123 42 2024 --batch-size 32 --workers 2
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import config
import common


def latest_progress(run_dir: Path) -> str:
    """Return compact current batch progress from console.log + last epoch from log.txt."""
    batch_str = "starting..."
    console_log = run_dir / "console.log"
    if console_log.exists():
        try:
            with open(console_log, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 4096))
                tail = f.read().decode("utf-8", errors="ignore")
            chunks = [c.strip() for c in re.split(r"[\r\n]+", tail) if c.strip()]
            for line in reversed(chunks):
                if any(k in line for k in ("VRAM cache", "epoch ", "dev eval", "scoring FP32", "final SWA")):
                    batch_str = line[:90]
                    break
        except Exception:
            pass

    ep_str = ""
    log_txt = run_dir / "log.txt"
    if log_txt.exists():
        lines = [l.strip() for l in log_txt.read_text().splitlines() if l.strip()]
        if lines:
            ep_str = f" | Last: {lines[-1].split('(')[0].strip()}"
    return f"{batch_str}{ep_str}"


def stage_local_audio_on_kaggle():
    """Copy train/dev/train_aug audio off slow /kaggle/input FUSE onto fast local NVMe once."""
    if not Path("/kaggle/working").exists():
        return
    local_stage = Path("/kaggle/working/fast_local")
    marker = local_stage / ".staged_ok"
    if marker.exists():
        print(f"Fast local NVMe audio already staged at {local_stage}")
        return

    src_train = common.split_dir("train")
    src_train_flac = src_train / "flac" if (src_train / "flac").exists() else src_train
    src_dev = common.split_dir("dev")
    src_dev_flac = src_dev / "flac" if (src_dev / "flac").exists() else src_dev

    # Only needed if reading from slow /kaggle/input
    if "/kaggle/input" not in str(src_train_flac):
        return

    print("=" * 70)
    print("Staging train/dev/aug audio from slow /kaggle/input -> fast local NVMe...")
    print("(One-time copy so GPUs stay at 80-95% instead of waiting on 6 files/s)")
    print("=" * 70)

    (local_stage / "train_flac").mkdir(parents=True, exist_ok=True)
    (local_stage / "aug_flac").mkdir(parents=True, exist_ok=True)
    (local_stage / "dev" / "flac").mkdir(parents=True, exist_ok=True)

    aug_proto = config.TRAIN_AUG_DIR / "protocol_aug.txt"
    if not aug_proto.exists() and Path("/kaggle/input").exists():
        hit = common.find_file_fast("protocol_aug.txt", [Path("/kaggle/input")])
        if hit:
            aug_proto = hit
    src_aug_flac = aug_proto.parent / "flac" if (aug_proto.parent / "flac").exists() else aug_proto.parent

    pairs = []
    for src_dir, dst_dir in [
        (src_train_flac, local_stage / "train_flac"),
        (src_aug_flac, local_stage / "aug_flac"),
        (src_dev_flac, local_stage / "dev" / "flac"),
    ]:
        if src_dir.exists():
            for f in src_dir.iterdir():
                if f.is_file() and f.suffix == ".flac":
                    dst = dst_dir / f.name
                    if not dst.exists():
                        pairs.append((f, dst))

    if pairs:
        t0 = time.time()
        def _cp(item):
            s, d = item
            shutil.copy2(s, d)

        with ThreadPoolExecutor(max_workers=32) as ex:
            for i, _ in enumerate(ex.map(_cp, pairs), 1):
                if i % 10000 == 0 or i == len(pairs):
                    print(f"  Staged {i}/{len(pairs)} files ({time.time() - t0:.0f}s)")
    marker.write_text("ok\n")
    print(f"Fast NVMe staging complete -> {local_stage}")


def create_backup_zip(out_tag: str, seeds: list):
    """Zip checkpoints and scores for safe session handoff / download."""
    zip_path = config.BASE.parent / f"{out_tag}_backup.zip"
    if Path("/kaggle/working").exists():
        zip_path = Path("/kaggle/working") / f"{out_tag}_backup.zip"
    count = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for seed in seeds:
            for root_dir in [config.CHECKPOINT_DIR, config.SCORE_DIR]:
                d = root_dir / f"{out_tag}_seed{seed}"
                if d.exists():
                    for f in d.rglob("*"):
                        if f.is_file() and f.suffix != ".tmp":
                            arc = Path(root_dir.name) / d.name / f.relative_to(d)
                            zf.write(f, arc)
                            count += 1
    print(f"Saved session backup ({count} files) -> {zip_path}")


def main():
    parser = argparse.ArgumentParser(description="Run 3 seeds across available GPUs in parallel")
    parser.add_argument("--seeds", nargs="+", type=int, default=[123, 42, 2024])
    parser.add_argument("--out-tag", type=str, default="B_fp32")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Safe per-GPU batch size (default: 32; max recommended without LR scaling: 32-48)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--dev-every", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=5,
                        help="Mid-epoch checkpoint interval in minutes (default: 5)")
    parser.add_argument("--status-every", type=int, default=120,
                        help="Seconds between status prints to avoid notebook spam (default: 120)")
    parser.add_argument("--max-hours", type=float, default=0.0,
                        help="Optional auto-stop limit in hours (0 = no limit; backup zip still runs on stop/finish)")
    parser.add_argument("--vram-cache-gb", type=float, default=5.0,
                        help="GB of each GPU's VRAM to store raw audio waveforms (default: 5.0)")
    args = parser.parse_args()

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        sys.exit("ERROR: No GPU detected.")

    stage_local_audio_on_kaggle()

    max_concurrent = min(num_gpus, len(args.seeds))
    workers_per_proc = args.workers if max_concurrent > 1 else config.NUM_WORKERS
    start_time = time.time()
    max_sec = args.max_hours * 3600 if args.max_hours > 0 else float("inf")

    print("=" * 70)
    print(f"Parallel FP32 Runner | GPUs: {num_gpus} | Slots: {max_concurrent} | Batch/GPU: {args.batch_size}")
    limit_str = f"{args.max_hours}h" if args.max_hours > 0 else "None (manual stop / until done)"
    print(f"Seeds: {args.seeds} | Save every: {args.save_every}m | Time limit: {limit_str}")
    print("=" * 70)

    pending = list(args.seeds)
    active = {}
    finished = []

    def launch_next(gpu_id: int):
        if not pending:
            return
        seed = pending.pop(0)
        run_dir = config.CHECKPOINT_DIR / f"{args.out_tag}_seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        lf = open(run_dir / "console.log", "a")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        cmd = (
            f'"{sys.executable}" scripts/train_model_v2_fp32.py '
            f'--seed {seed} --out-tag {args.out_tag} '
            f'--batch-size {args.batch_size} --workers {workers_per_proc} '
            f'--dev-every {args.dev_every} --save-every {args.save_every} '
            f'--vram-cache-gb {args.vram_cache_gb} '
            f'&& "{sys.executable}" scripts/eval_model_v2.py --seed {seed} --tag {args.out_tag}'
        )
        proc = subprocess.Popen(cmd, shell=True, env=env, stdout=lf, stderr=subprocess.STDOUT)
        active[gpu_id] = (seed, proc, lf)
        print(f"[GPU {gpu_id}] Started Seed {seed} (train + eval)")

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
                    print(f"\n[GPU {gid}] Seed {seed} finished -> {'SUCCESS' if ret == 0 else f'CODE {ret}'}")
                    finished.append((seed, ret))
                    if time.time() - start_time < max_sec:
                        launch_next(gid)

            if active and (time.time() - start_time >= max_sec):
                print(f"\nApproaching {args.max_hours}h session limit — saving & backing up checkpoints...")
                for gid, (seed, proc, lf) in active.items():
                    proc.terminate()
                    lf.close()
                active.clear()
                break

            if active and (time.time() - last_status >= args.status_every):
                last_status = time.time()
                elapsed_h = (time.time() - start_time) / 3600
                print(f"[{time.strftime('%H:%M:%S')} | {elapsed_h:.2f}h] " + " || ".join(
                    f"GPU{gid}/S{seed}: {latest_progress(config.CHECKPOINT_DIR / f'{args.out_tag}_seed{seed}')}"
                    for gid, (seed, _, _) in sorted(active.items())
                ))
    except KeyboardInterrupt:
        print("\nInterrupted! Stopping GPU processes and saving backup...")
        for gid, (seed, proc, lf) in active.items():
            proc.terminate()
            lf.close()

    create_backup_zip(args.out_tag, args.seeds)
    print("Finished seeds:", finished)


if __name__ == "__main__":
    main()
