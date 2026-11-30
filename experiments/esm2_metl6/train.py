from __future__ import annotations

import argparse
import contextlib
import csv
import math
import os
import shutil
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .common import MODEL_NAME, ROSETTA_TARGETS, seed_everything, sha256_file, utc_now, write_json
from .data import BatchCollator, ManifestStream, Standardization, count_manifest_rows
from .model import ESM2RosettaRegressor
from .preflight import run_preflight


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone ESM-2 METL-6 Rosetta fine-tuning."
    )

    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("results/esm2_metl6/full_validation/manifest"),
    )
    parser.add_argument("--run-dir", type=Path, required=True)

    parser.add_argument(
        "--condition",
        required=True,
        choices=("GENTLE", "L2SP", "PARTIAL"),
    )

    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument("--effective-batch-size", type=int, default=64)
    parser.add_argument("--validation-batch-size", type=int, default=4)
    parser.add_argument("--shuffle-buffer", type=int, default=20_000)

    parser.add_argument("--max-epochs", type=int, default=8)
    parser.add_argument("--min-epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=0.0)

    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--gentle-encoder-lr", type=float, default=2e-6)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--l2sp-lambda", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    parser.add_argument(
        "--precision",
        choices=("bf16", "fp16", "fp32"),
        default="bf16",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="Disable activation checkpointing; not recommended for ESM-2 650M.",
    )

    return parser.parse_args()


def masked_mse(
    prediction: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    squared_error = (prediction.float() - labels.float()).square()
    active = mask.to(squared_error.dtype)

    error_sum = (squared_error * active).sum()
    count = active.sum()

    if count <= 0:
        raise RuntimeError("Encountered batch without active labels.")

    return error_sum / count, error_sum.detach(), count.detach()


def make_scheduler(
    optimizer: AdamW,
    total_updates: int,
    warmup_fraction: float = 0.05,
    final_lr_fraction: float = 0.10,
) -> LambdaLR:
    warmup_updates = max(1, math.ceil(total_updates * warmup_fraction))

    def multiplier(step: int) -> float:
        if step < warmup_updates:
            return float(step + 1) / float(warmup_updates)

        if total_updates <= warmup_updates:
            return final_lr_fraction

        progress = min(
            1.0,
            (step - warmup_updates) / float(total_updates - warmup_updates),
        )

        return final_lr_fraction + (
            1.0 - final_lr_fraction
        ) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda=multiplier)


def autocast_context(precision: str) -> contextlib.AbstractContextManager[Any]:
    if precision == "fp32":
        return contextlib.nullcontext()

    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def save_best_checkpoint(
    *,
    path: Path,
    model: ESM2RosettaRegressor,
    optimizer: AdamW,
    scheduler: LambdaLR,
    epoch: int,
    global_update: int,
    validation_mse: float,
    arguments: dict[str, Any],
) -> None:
    temporary_path = path.with_suffix(".tmp")

    payload = {
        "checkpoint_type": "best_validation_mse_only",
        "model_name": MODEL_NAME,
        "epoch": epoch,
        "global_update": global_update,
        "validation_mse": validation_mse,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "arguments": arguments,
    }

    torch.save(payload, temporary_path)
    temporary_path.replace(path)


@torch.inference_mode()
def evaluate_validation(
    *,
    model: ESM2RosettaRegressor,
    loader: DataLoader,
    device: torch.device,
    precision: str,
) -> float:
    model.eval()

    total_squared_error = 0.0
    total_active_labels = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        label_mask = batch["label_mask"].to(device, non_blocking=True)

        with autocast_context(precision):
            prediction = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

        _, error_sum, active_count = masked_mse(prediction, labels, label_mask)

        total_squared_error += float(error_sum.item())
        total_active_labels += int(active_count.item())

    if total_active_labels == 0:
        raise RuntimeError("Validation split has no active finite labels.")

    return total_squared_error / total_active_labels


def append_metrics(path: Path, row: dict[str, Any]) -> None:
    exists = path.exists()

    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "epoch",
                "global_update",
                "train_supervised_mse",
                "train_total_loss",
                "validation_mse",
                "best_validation_mse",
                "stale_epochs",
                "encoder_lr",
                "head_lr",
                "l2sp_penalty_mean",
            ],
            delimiter="\t",
            lineterminator="\n",
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)


def main() -> int:
    args = parse_args()

    if args.min_epochs < 1 or args.max_epochs < args.min_epochs:
        raise RuntimeError("Require 1 <= min_epochs <= max_epochs.")

    if args.patience < 1:
        raise RuntimeError("patience must be at least one epoch.")

    if args.microbatch_size < 1 or args.effective_batch_size < 1:
        raise RuntimeError("Batch sizes must be positive.")

    if args.effective_batch_size % args.microbatch_size != 0:
        raise RuntimeError(
            "effective_batch_size must be divisible by microbatch_size."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("This standalone ESM-2 650M trainer requires CUDA.")

    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "bf16 was requested but this CUDA device does not support it. "
            "Use --precision fp16 explicitly if appropriate."
        )

    if args.run_dir.exists():
        raise RuntimeError(
            f"Run directory already exists: {args.run_dir}. "
            "Choose a new directory; checkpoints are never overwritten."
        )

    args.run_dir.mkdir(parents=True)
    seed_everything(args.seed)

    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    preflight = run_preflight(
        manifest_dir=args.manifest_dir,
        report_path=args.run_dir / "preflight.json",
    )

    standardization_path = args.manifest_dir / "train_standardization.tsv"
    standardization = Standardization.from_tsv(standardization_path)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=args.local_files_only,
    )

    train_path = args.manifest_dir / "train.tsv.gz"
    val_path = args.manifest_dir / "val.tsv.gz"

    train_examples = count_manifest_rows(train_path)

    accumulation_steps = args.effective_batch_size // args.microbatch_size
    usable_examples = (
        train_examples // args.effective_batch_size
    ) * args.effective_batch_size
    microbatches_per_epoch = usable_examples // args.microbatch_size
    updates_per_epoch = usable_examples // args.effective_batch_size
    total_updates = updates_per_epoch * args.max_epochs

    if updates_per_epoch == 0:
        raise RuntimeError(
            "Training split is too small for the requested effective batch size."
        )

    train_dataset = ManifestStream(
        train_path,
        train=True,
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed,
    )
    val_dataset = ManifestStream(
        val_path,
        train=False,
        shuffle_buffer=0,
        seed=args.seed,
    )

    collator = BatchCollator(tokenizer, standardization)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.microbatch_size,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
        collate_fn=collator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.validation_batch_size,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
        collate_fn=collator,
    )

    device = torch.device("cuda")
    model = ESM2RosettaRegressor(
        condition=args.condition,
        local_files_only=args.local_files_only,
        gradient_checkpointing=not args.no_gradient_checkpointing,
    )
    model.to(device)
    model.move_l2sp_anchor_to(device)

    encoder_lr = (
        args.gentle_encoder_lr
        if args.condition == "GENTLE"
        else args.encoder_lr
    )

    encoder_parameters = model.encoder_trainable_parameters()
    head_parameters = [parameter for parameter in model.head.parameters() if parameter.requires_grad]

    if not encoder_parameters:
        raise RuntimeError("No trainable ESM encoder parameters remain.")

    optimizer = AdamW(
        [
            {
                "params": encoder_parameters,
                "lr": encoder_lr,
                "weight_decay": args.weight_decay,
            },
            {
                "params": head_parameters,
                "lr": args.head_lr,
                "weight_decay": args.weight_decay,
            },
        ]
    )

    scheduler = make_scheduler(
        optimizer=optimizer,
        total_updates=total_updates,
        warmup_fraction=0.05,
        final_lr_fraction=0.10,
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=(args.precision == "fp16")
    )

    run_config = {
        "created_at_utc": utc_now(),
        "model_name": MODEL_NAME,
        "condition": args.condition,
        "arguments": vars(args),
        "preflight": preflight,
        "parameter_summary": model.parameter_summary(),
        "train_manifest_sha256": sha256_file(train_path),
        "validation_manifest_sha256": sha256_file(val_path),
        "train_standardization_sha256": sha256_file(standardization_path),
        "schedule": {
            "effective_batch_size": args.effective_batch_size,
            "microbatch_size": args.microbatch_size,
            "gradient_accumulation_steps": accumulation_steps,
            "usable_examples_per_epoch": usable_examples,
            "dropped_examples_per_epoch": train_examples - usable_examples,
            "updates_per_epoch": updates_per_epoch,
            "maximum_updates": total_updates,
            "warmup_fraction": 0.05,
            "cosine_final_lr_fraction": 0.10,
            "max_epochs": args.max_epochs,
            "min_epochs": args.min_epochs,
            "patience": args.patience,
            "checkpoint_selection": "Rosetta validation MSE only",
            "proteingym_used_for_model_selection": False,
        },
        "target_policy": {
            "targets": list(ROSETTA_TARGETS),
            "excluded_targets": ["fa_atr", "fa_sol"],
            "constant_targets": (
                "Retained in manifests; inactive according to "
                "training_loss_active in train_standardization.tsv."
            ),
        },
    }
    write_json(args.run_dir / "run_config.json", run_config)

    print(
        f"[setup] condition={args.condition} "
        f"train_examples={train_examples} "
        f"usable_examples={usable_examples} "
        f"updates_per_epoch={updates_per_epoch} "
        f"accumulation_steps={accumulation_steps}",
        flush=True,
    )
    print(f"[setup] parameters={model.parameter_summary()}", flush=True)

    best_validation_mse = float("inf")
    stale_epochs = 0
    global_update = 0
    best_epoch = None
    metrics_path = args.run_dir / "epoch_metrics.tsv"
    best_checkpoint = args.run_dir / "best_validation_mse.pt"

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        train_dataset.set_epoch(epoch)

        supervised_error_sum = 0.0
        total_loss_sum = 0.0
        active_label_count = 0
        l2sp_sum = 0.0
        optimizer.zero_grad(set_to_none=True)

        for microbatch_index, batch in enumerate(train_loader):
            if microbatch_index >= microbatches_per_epoch:
                break

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            label_mask = batch["label_mask"].to(device, non_blocking=True)

            with autocast_context(args.precision):
                prediction = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                supervised_mse, error_sum, active_count = masked_mse(
                    prediction,
                    labels,
                    label_mask,
                )

            l2sp_penalty = model.l2sp_penalty()

            if args.condition == "L2SP":
                total_loss = supervised_mse + args.l2sp_lambda * l2sp_penalty
            else:
                total_loss = supervised_mse

            if not torch.isfinite(total_loss):
                raise RuntimeError(
                    f"Non-finite loss at epoch={epoch}, microbatch={microbatch_index}."
                )

            scaler.scale(total_loss / accumulation_steps).backward()

            supervised_error_sum += float(error_sum.item())
            active_label_count += int(active_count.item())
            total_loss_sum += float(total_loss.detach().item())
            l2sp_sum += float(l2sp_penalty.detach().item())

            if (microbatch_index + 1) % accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=args.max_grad_norm,
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_update += 1

        if active_label_count == 0:
            raise RuntimeError("Training epoch had no active labels.")

        train_supervised_mse = supervised_error_sum / active_label_count
        train_total_loss = total_loss_sum / microbatches_per_epoch
        l2sp_mean = l2sp_sum / microbatches_per_epoch

        validation_mse = evaluate_validation(
            model=model,
            loader=val_loader,
            device=device,
            precision=args.precision,
        )

        improved = validation_mse < (best_validation_mse - args.min_delta)

        if improved:
            best_validation_mse = validation_mse
            best_epoch = epoch
            stale_epochs = 0

            save_best_checkpoint(
                path=best_checkpoint,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                global_update=global_update,
                validation_mse=validation_mse,
                arguments=vars(args),
            )
        else:
            stale_epochs += 1

        metrics = {
            "epoch": epoch,
            "global_update": global_update,
            "train_supervised_mse": train_supervised_mse,
            "train_total_loss": train_total_loss,
            "validation_mse": validation_mse,
            "best_validation_mse": best_validation_mse,
            "stale_epochs": stale_epochs,
            "encoder_lr": optimizer.param_groups[0]["lr"],
            "head_lr": optimizer.param_groups[1]["lr"],
            "l2sp_penalty_mean": l2sp_mean,
        }
        append_metrics(metrics_path, metrics)

        print(
            "[epoch] "
            + " ".join(f"{key}={value}" for key, value in metrics.items()),
            flush=True,
        )

        if epoch >= args.min_epochs and stale_epochs >= args.patience:
            print(
                f"[early-stop] epoch={epoch}; "
                f"best_epoch={best_epoch}; "
                f"best_validation_mse={best_validation_mse}",
                flush=True,
            )
            break

    write_json(
        args.run_dir / "training_summary.json",
        {
            "completed_at_utc": utc_now(),
            "status": "PASS",
            "condition": args.condition,
            "best_epoch": best_epoch,
            "best_validation_mse": best_validation_mse,
            "best_checkpoint": str(best_checkpoint),
            "checkpoint_selection": "Rosetta validation MSE only",
            "proteingym_used_for_model_selection": False,
        },
    )

    print(
        f"PASS: condition={args.condition}; "
        f"best_epoch={best_epoch}; "
        f"best_validation_mse={best_validation_mse}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
