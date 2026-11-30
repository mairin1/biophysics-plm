from __future__ import annotations

import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROSETTA_TARGETS = (
    "total_score",
    "dslf_fa13",
    "fa_dun",
    "fa_elec",
    "fa_intra_rep",
    "fa_intra_sol_xover4",
    "fa_rep",
    "hbond_bb_sc",
    "hbond_lr_bb",
    "hbond_sc",
    "hbond_sr_bb",
    "lk_ball_wtd",
    "omega",
    "p_aa_pp",
    "pro_close",
    "rama_prepro",
    "ref",
    "yhh_planarity",
)

MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
MAX_PROTEIN_RESIDUES = 1022


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    """Serialize pathlib paths used in run configuration/provenance records."""
    if isinstance(value, Path):
        return str(value)
    raise TypeError(
        f"Object of type {type(value).__name__} is not JSON serializable"
    )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            indent=2,
            sort_keys=True,
            default=_json_default,
        )
        handle.write("\n")


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
