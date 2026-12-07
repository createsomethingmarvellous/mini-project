"""
Clean FP32 Retraining Script for Model B (Standalone - leaves original train_model.py untouched).

Fixes the 4 causes of Model B instability while keeping training fast:
  1. Pure FP32 precision (NO FP16 AMP, NO silent NaN skipping, NO BatchNorm overwriting).
  2. Standard AASIST Weighted CrossEntropyLoss([0.1, 0.9]) instead of Focal Loss.
  3. AASIST default Freq_aug (False unless explicitly enabled via --freq-aug).
  4. Safe batch size: defaults to 16 on 1 GPU, or 32 across 2+ GPUs (16 per GPU via DataParallel).
  5. Optional fast Dev validation schedule (--dev-every 5 for epochs < 50, every 1 for epochs >= 50)
     to save ~2 hours per seed without affecting SWA or best-checkpoint selection.

Saves checkpoints separately under checkpoints/<out_tag>_seed<seed>/ (default: B_fp32_seed<seed>)
so existing checkpoints remain completely untouched.

Usage:
    python scripts/train_model_v2_fp32.py --seed 123
    python scripts/train_model_v2_fp32.py --seed 123 --batch-size 32 --dev-every 5
"""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import config
import common
from common import protocol_path, read_protocol, split_dir
import aasist_bridge as ab
from utils import create_optimizer, seed_worker, set_seed


def pad_random_gpu(x: torch.Tensor, cut: int = 64600) -> torch.Tensor:
    """GPU-native equivalent of AASIST pad_random on a 1D float32 tensor."""
    x_len = x.numel()
    if x_len > cut:
        stt = int(torch.randint(0, x_len - cut + 1, (1,)).item())
        return x[stt: stt + cut]
    if x_len == cut:
        return x
    num_repeats = (cut // x_len) + 1
    return x.repeat(num_repeats)[:cut]


class VRAMAudioCache:
    """Lazy 5 GB GPU VRAM cache: fills on the fly during Epoch 0 without blocking startup.

    Lives only in the main GPU process (never touched by DataLoader workers).
    """

    def __init__(self, keys: list, vram_cache_gb: float, device: str):
        self.keys = keys
        self.device = device
        self.cut = 64600
        self.pool = None
        self.offsets = {}  # key -> (start_idx, length)
        self.cached_keys = set()
        self.cursor = 0
        self.cap_samples = 0
        self.full_announced = False

        if vram_cache_gb <= 0:
            return

        free_bytes, _ = torch.cuda.mem_get_info(0)
        safe_cap_gb = max(0.0, min(vram_cache_gb, (free_bytes / (1024 ** 3)) - 5.5))
        if safe_cap_gb < 0.5:
            print(f"Skipping VRAM cache (free VRAM too low: {free_bytes / 1024**3:.1f} GB)")
            return

        self.cap_samples = int(safe_cap_gb * (1024 ** 3) // 4)
        self.pool = torch.empty(self.cap_samples, dtype=torch.float32, device=device)
        print(f"Lazy VRAM Cache allocated: {safe_cap_gb:.2f} GB on {torch.cuda.get_device_name(0)} (fills live during Epoch 0!)")

    def assemble_batch(self, raw_xs, batch_y, cache_idxs):
        out_x = []
        for x_cpu, idx, raw_idx in zip(raw_xs, cache_idxs, range(len(raw_xs))):
            if idx >= 0:
                stt, length = self.offsets[self.keys[idx]]
                out_x.append(pad_random_gpu(self.pool[stt: stt + length], self.cut))
            else:
                # x_cpu is full raw tensor when lazy-caching, or already cropped (64600)
                t_gpu = x_cpu.to(self.device, non_blocking=True)
                key = self.keys[-idx - 2] if idx <= -2 else None
                if (
                    self.pool is not None
                    and key is not None
                    and key not in self.cached_keys
                    and self.cursor + t_gpu.numel() <= self.cap_samples
                ):
                    n = t_gpu.numel()
                    self.pool[self.cursor: self.cursor + n].copy_(t_gpu, non_blocking=True)
                    self.offsets[key] = (self.cursor, n)
                    self.cached_keys.add(key)
                    self.cursor += n
                elif self.pool is not None and not self.full_announced and len(self.cached_keys) > 0 and self.cursor + 64600 > self.cap_samples:
                    self.full_announced = True
                    used_gb = (self.cursor * 4) / (1024 ** 3)
                    print(f"\nVRAM Cache Full: {len(self.offsets)}/{len(self.keys)} files cached ({used_gb:.2f} GB VRAM)!")
                out_x.append(pad_random_gpu(t_gpu, self.cut))
        return torch.stack(out_x, dim=0), batch_y.view(-1).long().to(self.device)


class FastHybridTrainSet(torch.utils.data.Dataset):
    """Pure-CPU DataLoader Dataset: skips disk I/O for files already cached in VRAM."""

    def __init__(self, keys: list, paths: dict, labels: dict, cached_keys: set):
        self.keys = keys
        self.paths = paths
        self.labels = labels
        self.cached_keys = cached_keys

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        key = self.keys[index]
        label = self.labels[key]
        if key in self.cached_keys:
            return None, label, index
        x, _ = sf.read(str(self.paths[key]), dtype="float32")
        # Negative index encoding (-index - 2) lets main thread cache raw waveform into VRAM
        return torch.from_numpy(x), label, -index - 2


def hybrid_collate_fn(batch):
    xs = [b[0] for b in batch]
    ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
    idxs = [b[2] for b in batch]
    return xs, ys, idxs


def training_files(clean_only: bool):
    rows = read_protocol(protocol_path("train"))
    train_dir = split_dir("train")
    train_flac = train_dir / "flac" if (train_dir / "flac").exists() else train_dir
    paths = {r[1]: train_flac / f"{r[1]}.flac" for r in rows}

    if not clean_only:
        aug_protocol = config.TRAIN_AUG_DIR / "protocol_aug.txt"
        if not aug_protocol.exists():
            search_bases = [config.LOCAL_DATA]
            if Path("/kaggle/input").exists():
                search_bases.append(Path("/kaggle/input"))
            hit = common.find_file_fast("protocol_aug.txt", search_bases)
            if hit is not None:
                aug_protocol = hit
            else:
                sys.exit(
                    f"ERROR: augmented training set missing ({aug_protocol}). "
                    "Unpack train_aug.tar or attach train_aug dataset first."
                )
        aug_rows = read_protocol(aug_protocol)
        aug_dir = aug_protocol.parent
        aug_flac = aug_dir / "flac" if (aug_dir / "flac").exists() else aug_dir
        have = set(os.listdir(aug_flac)) if aug_flac.exists() else set()
        missing = [r[1] for r in aug_rows if f"{r[1]}.flac" not in have]
        if missing:
            sys.exit(
                f"ERROR: {len(missing)} augmented files missing (e.g. {missing[0]})."
            )
        rows += aug_rows
        paths.update({r[1]: aug_flac / f"{r[1]}.flac" for r in aug_rows})

    labels = {r[1]: int(r[4] == "bonafide") for r in rows}
    return paths, labels


def average_into(swa_state, model_state, n):
    """Running average of model weights for SWA."""
    if swa_state is None:
        return {k: v.detach().clone() for k, v in model_state.items()}
    for k, v in model_state.items():
        if v.dtype.is_floating_point:
            swa_state[k].mul_(n / (n + 1)).add_(v.detach(), alpha=1 / (n + 1))
        else:
            swa_state[k] = v.detach().clone()
    return swa_state


def eval_dev_fp32(model, loader, rows, out_path: Path, device: str) -> float:
    """Evaluate Dev set strictly in FP32 (no AMP autocast)."""
    model.eval()
    scores = []
    with torch.no_grad():
        for batch_x, _ in tqdm(loader, desc="dev eval", unit="batch", mininterval=15):
            _, out = model(batch_x.to(device))
            scores.extend(out[:, 1].cpu().numpy().ravel().tolist())
    assert len(scores) == len(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for row, sc in zip(rows, scores):
            f.write(f"{row[1]} {row[3]} {row[4]} {sc}\n")
    import numpy as np
    return ab.eer_from_rows(rows, np.array(scores, dtype=np.float64))


def main():
    parser = argparse.ArgumentParser(description="Clean FP32 AASIST training for Model B")
    parser.add_argument("--seed", type=int, choices=config.SEEDS, required=True)
    parser.add_argument("--out-tag", type=str, default="B_fp32",
                        help="Checkpoint prefix (default: B_fp32 -> checkpoints/B_fp32_seed<seed>)")
    parser.add_argument("--clean", action="store_true", help="Train on clean data only")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Default: 16 on 1 GPU, 32 on 2+ GPUs (16/GPU)")
    parser.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--freq-aug", action="store_true",
                        help="Enable Freq_aug (off by default to match AASIST config)")
    parser.add_argument("--dev-every", type=int, default=5,
                        help="Run Dev eval every N epochs for epochs < 50 (always every 1 epoch for >= 50)")
    parser.add_argument("--save-every", type=int, default=5,
                        help="Mid-epoch checkpoint save interval in minutes (default: 5)")
    parser.add_argument("--vram-cache-gb", type=float, default=5.0,
                        help="GB of each GPU's VRAM to cache raw audio waveforms (default: 5.0)")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        sys.exit("No GPU detected. Enable GPU runtime first.")
    device = "cuda"
    num_gpus = torch.cuda.device_count()

    conf = ab.load_aasist_config()
    set_seed(args.seed, conf)

    # Safe batch size: 16 per GPU
    if args.batch_size is not None:
        bs = args.batch_size
    else:
        bs = 16 * min(num_gpus, 2) if num_gpus >= 2 else 16

    run_dir = config.CHECKPOINT_DIR / f"{args.out_tag}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "last_checkpoint.pth"

    paths, labels = training_files(clean_only=args.clean)
    # Optional fast local staging: if reading from slow /kaggle/input, prefer /kaggle/working/fast_local if staged
    local_stage = Path("/kaggle/working/fast_local")
    if local_stage.exists():
        staged_map = {}
        for k, p in paths.items():
            rel_name = p.name
            for sub in ["train_flac", "aug_flac"]:
                cand = local_stage / sub / rel_name
                if cand.exists():
                    staged_map[k] = cand
                    break
            if k not in staged_map:
                staged_map[k] = p
        paths = staged_map
        print(f"Using fast local NVMe staged audio ({local_stage})")

    keys = list(paths)
    vram_cache = VRAMAudioCache(keys, args.vram_cache_gb, device)
    train_set = FastHybridTrainSet(keys, paths, labels, vram_cache.cached_keys)
    batches_per_epoch = len(train_set) // bs

    def epoch_loader(epoch, start_batch):
        gen = torch.Generator()
        gen.manual_seed(args.seed * 1000 + epoch)
        order = torch.randperm(len(train_set), generator=gen).tolist()
        order = order[start_batch * bs: batches_per_epoch * bs]
        kwargs = {
            "pin_memory": False,
            "num_workers": args.workers,
            "worker_init_fn": seed_worker,
            "generator": gen,
            "collate_fn": hybrid_collate_fn,
        }
        if args.workers > 0:
            kwargs["prefetch_factor"] = 4
        return torch.utils.data.DataLoader(
            train_set, batch_size=bs, sampler=order, drop_last=True, **kwargs
        )

    dev_rows = read_protocol(protocol_path("dev"))
    dev_dir = local_stage / "dev" if (local_stage / "dev" / "flac").exists() else split_dir("dev")
    dev_loader = ab.eval_loader(dev_rows, dev_dir, batch_size=128)

    print("=" * 65)
    print(f"Clean FP32 Training | Tag: {args.out_tag} | Seed: {args.seed}")
    print(f"GPUs: {num_gpus} | Batch Size: {bs} | Freq_aug: {args.freq_aug} | Precision: FP32")
    print(f"Train files: {len(paths)} | Dev files: {len(dev_rows)} | Batches/epoch: {batches_per_epoch}")
    print(f"Checkpoints: {run_dir}")
    print("=" * 65)

    model = ab.build_model(conf["model_config"], device)
    if num_gpus > 1:
        print(f"Enabling DataParallel across {num_gpus} GPUs.")
        model = nn.DataParallel(model)

    def get_raw_model(m):
        return m.module if isinstance(m, nn.DataParallel) else m

    optim_config = dict(conf["optim_config"])
    optim_config["epochs"] = conf["num_epochs"]
    optim_config["steps_per_epoch"] = batches_per_epoch
    optimizer, scheduler = create_optimizer(model.parameters(), optim_config)

    # Standard AASIST Weighted Cross-Entropy (no Focal Loss)
    criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor([0.1, 0.9]).to(device))

    state = {
        "epoch": 0, "batch": 0, "loss_sum": 0.0, "seen": 0,
        "minutes": 0.0, "best_dev_eer": 100.0, "swa": None, "n_swa": 0,
    }
    if ckpt_path.exists():
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        except TypeError:
            ckpt = torch.load(ckpt_path, map_location=device)
        clean_weights = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in ckpt["model"].items()
        }
        get_raw_model(model).load_state_dict(clean_weights)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        state = ckpt["state"]
        print(f"Resuming from epoch {state['epoch']}, batch {state['batch']}/{batches_per_epoch}")

    def save_checkpoint():
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save(
            {
                "model": get_raw_model(model).state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "state": state,
            },
            tmp,
        )
        tmp.replace(ckpt_path)

    save_every = max(1, args.save_every) * 60
    last_save = time.time()

    for epoch in range(state["epoch"], conf["num_epochs"]):
        start, minutes_before = time.time(), state["minutes"]
        model.train()
        bar = tqdm(
            epoch_loader(epoch, state["batch"]),
            desc=f"epoch {epoch:03d}",
            total=batches_per_epoch,
            initial=state["batch"],
            unit="batch",
            mininterval=30,
        )
        for raw_xs, batch_y, cache_idxs in bar:
            batch_x, batch_y = vram_cache.assemble_batch(raw_xs, batch_y, cache_idxs)

            optimizer.zero_grad()
            _, out = model(batch_x, Freq_aug=args.freq_aug)
            loss = criterion(out, batch_y)

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(
                    f"NaN/Inf loss encountered at epoch {epoch}, batch {state['batch']} in FP32!"
                )

            loss.backward()
            optimizer.step()
            scheduler.step()

            state["batch"] += 1
            state["loss_sum"] += float(loss.item()) * batch_x.size(0)
            state["seen"] += batch_x.size(0)

            if time.time() - last_save >= save_every:
                state["minutes"] = minutes_before + (time.time() - start) / 60
                save_checkpoint()
                last_save = time.time()

        minutes = minutes_before + (time.time() - start) / 60
        bar.close()

        run_dev = (epoch >= 50) or (epoch == 0) or (epoch % max(1, args.dev_every) == 0) or (epoch == conf["num_epochs"] - 1)
        if run_dev:
            dev_eer = eval_dev_fp32(model, dev_loader, dev_rows, run_dir / "dev_scores.txt", device)
            if dev_eer <= state["best_dev_eer"]:
                state["best_dev_eer"] = dev_eer
                raw_m = get_raw_model(model)
                state["swa"] = average_into(state["swa"], raw_m.state_dict(), state["n_swa"])
                state["n_swa"] += 1
                torch.save(raw_m.state_dict(), run_dir / "best_dev.pth")
            dev_str = f"{dev_eer:.3f}%"
        else:
            dev_str = "skipped (<50)"

        loss_avg = state["loss_sum"] / max(state["seen"], 1)
        state.update(epoch=epoch + 1, batch=0, loss_sum=0.0, seen=0, minutes=0.0)
        save_checkpoint()
        last_save = time.time()

        left = conf["num_epochs"] - epoch - 1
        line = (
            f"epoch {epoch:03d}  loss {loss_avg:.5f}  dev EER {dev_str}  "
            f"({minutes:.1f} min, ~{minutes * left / 60:.1f} h left)"
        )
        print(line)
        with open(run_dir / "log.txt", "a") as f:
            f.write(line + "\n")

    if not (run_dir / "swa.pth").exists():
        if state["swa"] is None:
            sys.exit("ERROR: No SWA weights accumulated.")
        raw_m = get_raw_model(model)
        raw_m.load_state_dict(state["swa"])
        bn_set = ab.TrainSet(paths, labels)
        bn_loader = torch.utils.data.DataLoader(bn_set, batch_size=bs, num_workers=args.workers)
        print("Updating BatchNorm statistics for final SWA model ...")
        torch.optim.swa_utils.update_bn(
            tqdm(bn_loader, desc="final SWA", unit="batch", mininterval=30),
            raw_m,
            device=device,
        )
        torch.save(raw_m.state_dict(), run_dir / "swa.pth")

    print(f"Done. Final SWA model saved at: {run_dir / 'swa.pth'}")


if __name__ == "__main__":
    main()
