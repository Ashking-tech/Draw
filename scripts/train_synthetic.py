#!/usr/bin/env python3
"""Train the patch stroke predictor on synthetic or prepared real patches.

Synthetic mode is plan.md Phase 2. Real mode loads the show-disjoint patch
dataset from scripts/prepare_anime_dataset.py (use --init-from to fine-tune
from an existing synthetic checkpoint).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch

from dcomp.ml.data.patches import (
    SyntheticPatchConfig,
    generate_patch_pool,
    render_cubics_cv2,
)
from dcomp.ml.data.real_patches import load_patch_pool
from dcomp.ml.losses import StrokeLossWeights, stroke_matching_loss
from dcomp.ml.models import StrokeModelConfig, StrokePredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/synthetic/smoke"))
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Optional earlier checkpoint to continue milestone training from.",
    )
    parser.add_argument("--train-patches", type=int, default=1000)
    parser.add_argument("--val-patches", type=int, default=64)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--milestone",
        type=int,
        choices=(1, 3, 10),
        default=10,
        help="Synthetic active-stroke cap: 1 -> 3 -> 10 milestone (synthetic only).",
    )
    parser.add_argument(
        "--dataset",
        choices=("synthetic", "real"),
        default="synthetic",
        help="Use generated synthetic patches or a prepared real patch directory.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/real_patches/anime_v1"),
        help="Real mode: directory containing patches_train.npz / patches_val.npz.",
    )
    parser.add_argument(
        "--max-train-patches",
        type=int,
        default=0,
        help="Real mode: cap loaded train patches (0 = all).",
    )
    parser.add_argument(
        "--max-val-patches",
        type=int,
        default=0,
        help="Real mode: cap loaded validation patches (0 = all).",
    )
    parser.add_argument(
        "--architecture",
        choices=("v1", "v2"),
        default="v1",
        help="Model architecture: v1 (existing 3.1M) or v2 (higher-resolution ~7M).",
    )
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--curve-samples",
        type=int,
        default=0,
        help="0 = match control points; >=2 = match sampled points along each cubic.",
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Random horizontal/vertical flips per patch during training.",
    )
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--existence-weight", type=float, default=1.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--preview-samples", type=int, default=5)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pool_to_device(
    pool: dict[str, np.ndarray], indices: np.ndarray, device: torch.device
) -> dict[str, torch.Tensor]:
    line_map = torch.from_numpy(pool["line_map"][indices]).to(device)
    strokes = torch.from_numpy(pool["strokes"][indices]).to(device)
    valid = torch.from_numpy(pool["valid"][indices]).to(device)
    return {"line_map": line_map, "strokes": strokes, "valid": valid}


def augment_batch(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Apply independent random horizontal/vertical flips to patches and targets."""
    line_map = batch["line_map"]
    strokes = batch["strokes"]
    batch_size = line_map.shape[0]
    device = line_map.device
    flip_x = torch.rand(batch_size, device=device) < 0.5
    if bool(flip_x.any()):
        idx = flip_x.nonzero(as_tuple=False).squeeze(1)
        line_map[idx] = torch.flip(line_map[idx], dims=[-1])
        strokes[idx, :, :, 0] = 1.0 - strokes[idx, :, :, 0]
    flip_y = torch.rand(batch_size, device=device) < 0.5
    if bool(flip_y.any()):
        idx = flip_y.nonzero(as_tuple=False).squeeze(1)
        line_map[idx] = torch.flip(line_map[idx], dims=[-2])
        strokes[idx, :, :, 1] = 1.0 - strokes[idx, :, :, 1]
    return batch


def evaluate(
    model: StrokePredictor,
    pool: dict[str, np.ndarray],
    *,
    device: torch.device,
    weights: StrokeLossWeights,
    batch_size: int = 32,
) -> dict[str, float]:
    model.eval()
    n = len(pool["valid"])
    totals = {"loss": 0.0, "coordinate_l1": 0.0, "existence_bce": 0.0}
    matched = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, n, batch_size):
            idx = np.arange(start, min(start + batch_size, n))
            batch = pool_to_device(pool, idx, device)
            out = model(batch["line_map"])
            loss = stroke_matching_loss(
                out["points"],
                out["exist_logits"],
                batch["strokes"],
                batch["valid"],
                weights=weights,
            )
            count = len(idx)
            for key in totals:
                totals[key] += float(loss[key].detach().cpu()) * count
            matched += float(loss["matched_strokes"].detach().cpu())
            pred_active = out["exist_logits"] > 0
            correct += int((pred_active == batch["valid"]).sum().detach().cpu())
            total += batch["valid"].numel()
    model.train()
    return {
        "loss": totals["loss"] / n,
        "coordinate_l1": totals["coordinate_l1"] / n,
        "existence_bce": totals["existence_bce"] / n,
        "matched_strokes_per_patch": matched / n,
        "existence_accuracy": correct / max(1, total),
    }


def make_preview(
    model: StrokePredictor,
    val_pool: dict[str, np.ndarray],
    *,
    device: torch.device,
    path: Path,
    samples: int = 5,
) -> None:
    model.eval()
    count = min(samples, len(val_pool["valid"]))
    with torch.no_grad():
        idx = np.arange(count)
        batch = pool_to_device(val_pool, idx, device)
        out = model(batch["line_map"])
        points = out["points"].detach().cpu().numpy()
        active = (torch.sigmoid(out["exist_logits"]) > 0.5).detach().cpu().numpy()
    rows = []
    for i in range(count):
        target = (np.clip(val_pool["line_map"][i, 0], 0, 1) * 255).astype(np.uint8)
        pred = render_cubics_cv2(
            points[i],
            height=64,
            width=64,
            valid=active[i],
            line_width_px=2.0,
            samples_per_segment=12,
        )
        pred_u8 = (np.clip(pred, 0, 1) * 255).astype(np.uint8)
        overlay = np.zeros((64, 64, 3), dtype=np.uint8)
        overlay[..., 2] = target  # target in red
        overlay[..., 1] = pred_u8  # prediction in green; overlap yellow
        target_rgb = np.repeat(target[..., None], 3, axis=2)
        pred_rgb = np.repeat(pred_u8[..., None], 3, axis=2)
        row = np.concatenate([target_rgb, pred_rgb, overlay], axis=1)
        rows.append(cv2.copyMakeBorder(row, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(64, 64, 64)))
    grid = np.concatenate(rows, axis=0)
    grid = cv2.resize(grid, (grid.shape[1] * 2, grid.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), grid)
    model.train()


def main() -> None:
    args = parse_args()
    if args.steps < 1:
        raise ValueError("--steps must be >= 1")
    if args.dataset == "synthetic" and (args.train_patches < 1 or args.val_patches < 1):
        raise ValueError("patch counts must be >= 1")
    if args.dataset == "real" and args.milestone != 10:
        raise ValueError("--milestone is only supported with --dataset synthetic")
    if args.max_train_patches < 0 or args.max_val_patches < 0:
        raise ValueError("patch caps must be >= 0")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.curve_samples not in (0,) and args.curve_samples < 2:
        raise ValueError("--curve-samples must be 0 or >= 2")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("--dropout must be in [0, 1)")
    seed_everything(args.seed)
    device = choose_device(args.device)
    torch.set_float32_matmul_precision("high")

    patch_cfg = (
        SyntheticPatchConfig(max_strokes=args.milestone) if args.dataset == "synthetic" else None
    )
    if args.architecture == "v1":
        model_cfg = StrokeModelConfig(dropout=args.dropout)
    else:
        model_cfg = StrokeModelConfig(
            architecture="v2",
            d_model=256,
            n_heads=8,
            n_layers=6,
            dim_feedforward=1024,
            dropout=args.dropout,
        )
    model = StrokePredictor(model_cfg).to(device)
    if args.init_from is not None:
        payload = torch.load(args.init_from, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or "model_state" not in payload:
            raise ValueError(f"{args.init_from} is not a stroke model checkpoint")
        model.load_state_dict(payload["model_state"])
        print(f"initialized weights from {args.init_from}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loss_weights = StrokeLossWeights(
        existence=args.existence_weight,
        existence_pos_weight=args.pos_weight,
        curve_samples=args.curve_samples,
    )

    print(
        f"device={device} params={model.parameter_count():,} "
        f"architecture={args.architecture} dataset={args.dataset} "
        f"steps={args.steps} curve_samples={args.curve_samples} augment={args.augment}",
        flush=True,
    )
    t0 = time.perf_counter()
    if args.dataset == "real":
        print(
            f"loading real patches from {args.data_dir} "
            f"(caps train={args.max_train_patches or 'all'}, "
            f"val={args.max_val_patches or 'all'})",
            flush=True,
        )
        train_pool = load_patch_pool(
            args.data_dir / "patches_train.npz",
            max_patches=args.max_train_patches,
            seed=args.seed,
        )
        val_pool = load_patch_pool(
            args.data_dir / "patches_val.npz",
            max_patches=args.max_val_patches,
            seed=args.seed + 1000,
        )
        patch_size = int(train_pool["line_map"].shape[2])
        if patch_size != model_cfg.patch_size:
            raise ValueError(
                f"real patch size {patch_size} != model patch size {model_cfg.patch_size}"
            )
        print(
            f"loaded real pools in {time.perf_counter() - t0:.2f}s: "
            f"{len(train_pool['valid'])} train / {len(val_pool['valid'])} val patches",
            flush=True,
        )
    else:
        patch_cfg = SyntheticPatchConfig(max_strokes=args.milestone)
        print(
            f"train_patches={args.train_patches} val_patches={args.val_patches} "
            f"milestone={args.milestone}",
            flush=True,
        )
        train_pool = generate_patch_pool(
            args.train_patches, split="train", seed=args.seed, config=patch_cfg
        )
        val_pool = generate_patch_pool(
            args.val_patches, split="val", seed=args.seed + 1000, config=patch_cfg
        )
        print(f"generated pools in {time.perf_counter() - t0:.2f}s", flush=True)
    train_patch_count = len(train_pool["valid"])
    val_patch_count = len(val_pool["valid"])

    rng = np.random.default_rng(args.seed + 12345)
    recent = {"loss": 0.0, "coordinate_l1": 0.0, "existence_bce": 0.0}
    recent_count = 0
    t_train = time.perf_counter()
    for step in range(1, args.steps + 1):
        indices = rng.integers(0, train_patch_count, size=args.batch_size)
        batch = pool_to_device(train_pool, indices, device)
        if args.augment:
            batch = augment_batch(batch)
        out = model(batch["line_map"])
        losses = stroke_matching_loss(
            out["points"],
            out["exist_logits"],
            batch["strokes"],
            batch["valid"],
            weights=loss_weights,
        )
        optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()
        for key in recent:
            recent[key] += float(losses[key].detach().cpu())
        recent_count += 1

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"step {step:5d}/{args.steps} loss={recent['loss'] / recent_count:.4f} "
                f"coord={recent['coordinate_l1'] / recent_count:.4f} "
                f"bce={recent['existence_bce'] / recent_count:.4f} lr={lr_now:.2e}",
                flush=True,
            )
            recent = {key: 0.0 for key in recent}
            recent_count = 0

        if args.eval_every > 0 and step % args.eval_every == 0 and step != args.steps:
            val_metrics = evaluate(model, val_pool, device=device, weights=loss_weights)
            print(
                f"  val step {step}: loss={val_metrics['loss']:.4f} "
                f"coord={val_metrics['coordinate_l1']:.4f} "
                f"exist_acc={val_metrics['existence_accuracy']:.3f}",
                flush=True,
            )

    train_sec = time.perf_counter() - t_train
    val_metrics = evaluate(model, val_pool, device=device, weights=loss_weights)
    print(
        f"val loss={val_metrics['loss']:.4f} coord={val_metrics['coordinate_l1']:.4f} "
        f"bce={val_metrics['existence_bce']:.4f} "
        f"exist_acc={val_metrics['existence_accuracy']:.3f} "
        f"matched={val_metrics['matched_strokes_per_patch']:.2f}/patch",
        flush=True,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state": model.state_dict(),
        "model_config": asdict(model_cfg),
        "patch_config": asdict(patch_cfg) if patch_cfg is not None else None,
        "dataset": args.dataset,
        "data_dir": str(args.data_dir) if args.dataset == "real" else None,
        "steps": args.steps,
        "seed": args.seed,
        "milestone": args.milestone,
        "init_from": str(args.init_from) if args.init_from is not None else None,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "val_metrics": val_metrics,
    }
    checkpoint_path = args.out / "model.pt"
    torch.save(checkpoint, checkpoint_path)
    metrics = {
        "device": str(device),
        "dataset": args.dataset,
        "data_dir": str(args.data_dir) if args.dataset == "real" else None,
        "parameter_count": model.parameter_count(),
        "architecture": args.architecture,
        "curve_samples": args.curve_samples,
        "augment": bool(args.augment),
        "train_seconds": train_sec,
        "train_patches": train_patch_count,
        "val_patches": val_patch_count,
        "milestone": args.milestone,
        "init_from": str(args.init_from) if args.init_from is not None else None,
        "val": val_metrics,
    }
    (args.out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if args.preview_samples > 0:
        make_preview(
            model,
            val_pool,
            device=device,
            path=args.out / "preview.png",
            samples=args.preview_samples,
        )
    print(
        f"saved {checkpoint_path} and {args.out / 'metrics.json'} in {train_sec:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
