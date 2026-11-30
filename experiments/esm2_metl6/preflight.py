from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from typing import Any

from .common import MODEL_NAME, ROSETTA_TARGETS, sha256_file, utc_now, write_json


def _scan_own_imports(package_dir: Path) -> list[str]:
    forbidden_fragments = ("evodiff", "esm2_pg")
    violations: list[str] = []

    for path in sorted(package_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        for node in ast.walk(tree):
            names: list[str] = []

            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]

            for name in names:
                lower = name.lower()
                if any(fragment in lower for fragment in forbidden_fragments):
                    violations.append(f"{path}: forbidden import {name!r}")

    return violations


def run_preflight(
    *,
    manifest_dir: Path,
    report_path: Path,
) -> dict[str, Any]:
    manifest_dir = manifest_dir.resolve()
    validation_dir = manifest_dir.parent
    summary_path = validation_dir / "validation_summary.json"
    provenance_path = manifest_dir / "manifest_provenance.json"
    standardization_path = manifest_dir / "train_standardization.tsv"

    required_files = [
        summary_path,
        provenance_path,
        standardization_path,
        manifest_dir / "train.tsv.gz",
        manifest_dir / "val.tsv.gz",
        manifest_dir / "test.tsv.gz",
        manifest_dir / "supertest.tsv.gz",
    ]

    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise RuntimeError(f"Manifest preflight missing required files: {missing}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    if summary.get("status") != "PASS":
        raise RuntimeError(
            f"Validation has not passed: status={summary.get('status')!r}"
        )

    if summary.get("training_permitted") is not True:
        raise RuntimeError("Validation summary does not permit training.")

    if summary.get("manifest_created") is not True:
        raise RuntimeError("Validation summary reports no manifest was created.")

    if summary.get("error_count") != 0:
        raise RuntimeError(
            f"Validation summary has error_count={summary.get('error_count')}."
        )

    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))

    if provenance.get("rosetta_targets") != list(ROSETTA_TARGETS):
        raise RuntimeError("Manifest Rosetta target list differs from standalone target list.")

    if provenance.get("explicit_excluded_training_targets") != ["fa_atr", "fa_sol"]:
        raise RuntimeError("Manifest exclusion policy for fa_atr/fa_sol is unexpected.")

    inactive_rows: list[dict[str, str]] = []
    active_rows = 0

    with standardization_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {
            "pdb_fn",
            "target",
            "training_loss_active",
            "training_loss_inactivation_reason",
        }

        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise RuntimeError(
                "train_standardization.tsv lacks the required explicit loss-mask fields."
            )

        rows = list(reader)

    if len(rows) != 6 * len(ROSETTA_TARGETS):
        raise RuntimeError(
            f"Expected {6 * len(ROSETTA_TARGETS)} protein-target rows in "
            f"train_standardization.tsv; found {len(rows)}."
        )

    for row in rows:
        if row["training_loss_active"] == "1":
            active_rows += 1
        else:
            inactive_rows.append(row)

    if active_rows == 0:
        raise RuntimeError("No active supervised targets remain after standardization.")

    package_dir = Path(__file__).resolve().parent
    forbidden_imports = _scan_own_imports(package_dir)

    if forbidden_imports:
        raise RuntimeError(
            "Standalone experiment contains forbidden legacy imports:\n"
            + "\n".join(forbidden_imports)
        )

    report = {
        "generated_at_utc": utc_now(),
        "status": "PASS",
        "model_name": MODEL_NAME,
        "manifest_directory": str(manifest_dir),
        "validation_summary_sha256": sha256_file(summary_path),
        "manifest_provenance_sha256": sha256_file(provenance_path),
        "training_standardization_sha256": sha256_file(standardization_path),
        "rosetta_target_count": len(ROSETTA_TARGETS),
        "active_protein_target_losses": active_rows,
        "inactive_protein_target_losses": [
            {
                "pdb_fn": row["pdb_fn"],
                "target": row["target"],
                "reason": row["training_loss_inactivation_reason"],
            }
            for row in inactive_rows
        ],
        "forbidden_legacy_imports": [],
        "unavailable_checkin2_exports_required": False,
    }

    write_json(report_path, report)
    return report
