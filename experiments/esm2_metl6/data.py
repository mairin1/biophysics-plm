from __future__ import annotations

import csv
import gzip
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import torch
from torch.utils.data import IterableDataset

from .common import MAX_PROTEIN_RESIDUES, ROSETTA_TARGETS


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


class Standardization:
    """Training-only per-protein/per-target standardization metadata."""

    def __init__(self, values: dict[str, dict[str, dict[str, Any]]]) -> None:
        self.values = values

    @classmethod
    def from_tsv(cls, path: Path) -> "Standardization":
        values: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")

            required = {
                "pdb_fn",
                "target",
                "finite_train_rows",
                "mean",
                "std_population_ddof0",
                "training_loss_active",
                "training_loss_inactivation_reason",
            }

            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise RuntimeError(
                    f"Standardization file lacks required columns: {path}\n"
                    f"Observed columns: {reader.fieldnames}"
                )

            for row in reader:
                pdb_fn = row["pdb_fn"]
                target = row["target"]

                if target not in ROSETTA_TARGETS:
                    raise RuntimeError(
                        f"Unexpected target {target!r} in standardization file."
                    )

                values[pdb_fn][target] = {
                    "mean": float(row["mean"]),
                    "std": float(row["std_population_ddof0"]),
                    "active": _as_bool(row["training_loss_active"]),
                    "reason": row["training_loss_inactivation_reason"],
                    "finite_train_rows": int(row["finite_train_rows"]),
                }

        expected_targets = set(ROSETTA_TARGETS)

        for pdb_fn, target_map in values.items():
            missing = expected_targets.difference(target_map)
            extra = set(target_map).difference(expected_targets)

            if missing or extra:
                raise RuntimeError(
                    f"Invalid standardization target set for {pdb_fn}: "
                    f"missing={sorted(missing)}, extra={sorted(extra)}"
                )

            for target, info in target_map.items():
                if info["active"]:
                    if not math.isfinite(info["std"]) or info["std"] <= 0.0:
                        raise RuntimeError(
                            f"Active target has invalid standard deviation: "
                            f"{pdb_fn} / {target} / {info['std']}"
                        )

        if len(values) != 6:
            raise RuntimeError(
                f"Expected six selected proteins in standardization file; got {len(values)}."
            )

        return cls(dict(values))

    def normalize(
        self,
        pdb_fn: str,
        target: str,
        raw_value: float,
    ) -> tuple[float, bool]:
        info = self.values[pdb_fn][target]

        if not info["active"] or not math.isfinite(raw_value):
            return 0.0, False

        return (raw_value - info["mean"]) / info["std"], True

    def active_targets(self, pdb_fn: str) -> list[str]:
        return [
            target
            for target in ROSETTA_TARGETS
            if self.values[pdb_fn][target]["active"]
        ]


def count_manifest_rows(path: Path) -> int:
    """Count data rows in a compressed TSV without loading them into memory."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        next(handle, None)
        return sum(1 for _ in handle)


class ManifestStream(IterableDataset):
    """
    Streaming compressed-manifest dataset.

    Training uses deterministic bounded-buffer shuffle. Validation is streamed
    in manifest order. num_workers must remain zero: each worker would otherwise
    independently stream the entire compressed file.
    """

    def __init__(
        self,
        path: Path,
        *,
        train: bool,
        shuffle_buffer: int,
        seed: int,
    ) -> None:
        super().__init__()
        self.path = path
        self.train = train
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[dict[str, str]]:
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            raise RuntimeError(
                "ManifestStream requires DataLoader(num_workers=0), because "
                "each worker would otherwise reread the full gzip manifest."
            )

        rng = random.Random(self.seed + 1_000_003 * self.epoch)
        buffer: list[dict[str, str]] = []

        with gzip.open(self.path, "rt", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")

            required = {
                "pdb_fn",
                "reconstructed_sequence",
                "physical_row_position_zero_based",
                "split_assignment",
                *ROSETTA_TARGETS,
            }

            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise RuntimeError(
                    f"Manifest {self.path} lacks required columns.\n"
                    f"Observed: {reader.fieldnames}"
                )

            for row in reader:
                sequence = row["reconstructed_sequence"]

                if not sequence:
                    raise RuntimeError("Manifest contains an empty reconstructed sequence.")

                if len(sequence) > MAX_PROTEIN_RESIDUES:
                    raise RuntimeError(
                        f"Sequence exceeds ESM-2 residue limit ({MAX_PROTEIN_RESIDUES}): "
                        f"{row['pdb_fn']} at physical row "
                        f"{row['physical_row_position_zero_based']}"
                    )

                if not self.train:
                    yield row
                    continue

                buffer.append(row)

                if len(buffer) >= self.shuffle_buffer:
                    index = rng.randrange(len(buffer))
                    yield buffer.pop(index)

        if self.train:
            while buffer:
                index = rng.randrange(len(buffer))
                yield buffer.pop(index)


class BatchCollator:
    def __init__(self, tokenizer: Any, standardization: Standardization) -> None:
        self.tokenizer = tokenizer
        self.standardization = standardization

    def __call__(self, rows: list[dict[str, str]]) -> dict[str, Any]:
        sequences = [row["reconstructed_sequence"] for row in rows]

        encoded = self.tokenizer(
            sequences,
            add_special_tokens=True,
            padding=True,
            truncation=False,
            return_attention_mask=True,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]

        # Each ESM sequence must consist of residues plus <cls>/<eos>.
        observed_residue_counts = attention_mask.sum(dim=1) - 2
        expected_residue_counts = torch.tensor(
            [len(sequence) for sequence in sequences],
            dtype=observed_residue_counts.dtype,
        )

        if not torch.equal(observed_residue_counts.cpu(), expected_residue_counts):
            raise RuntimeError(
                "Tokenizer residue count does not equal validated reconstructed "
                "sequence length. Refusing to silently truncate or mis-tokenize."
            )

        labels = torch.zeros((len(rows), len(ROSETTA_TARGETS)), dtype=torch.float32)
        label_mask = torch.zeros_like(labels, dtype=torch.bool)

        for row_index, row in enumerate(rows):
            pdb_fn = row["pdb_fn"]

            for target_index, target in enumerate(ROSETTA_TARGETS):
                try:
                    raw_value = float(row[target])
                except ValueError:
                    raw_value = float("nan")

                normalized, active = self.standardization.normalize(
                    pdb_fn,
                    target,
                    raw_value,
                )

                if active:
                    labels[row_index, target_index] = normalized
                    label_mask[row_index, target_index] = True

        if not label_mask.any():
            raise RuntimeError("Batch has no active finite Rosetta labels.")

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "label_mask": label_mask,
            "pdb_fns": [row["pdb_fn"] for row in rows],
            "physical_positions": [
                int(row["physical_row_position_zero_based"]) for row in rows
            ],
        }
