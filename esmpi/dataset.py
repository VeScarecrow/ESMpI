# -*- coding: utf-8 -*-
"""The protein table, the train/test split, and where things live on disk.

The only raw inputs are the IPC2 release (``data/raw/ipc_protein_all.csv``)
and its official 75/25 partition.  Rows are keyed by the normalized sequence,
and ``global_idx`` is the row position in the master table, which every other
artifact uses to align itself.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gbms.scale import DIMS, count_ionizable, normalize_sequence

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DERIVED = ROOT / "data" / "derived"
EXTERNAL = ROOT / "data" / "external"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

SCALE_FILES = {"pidb": "pka_gbms.json", "ipc": "pka_gbms_ipc.json"}


def build_master() -> pd.DataFrame:
    """Combine the IPC2 release with the official 75/25 partition.

    Returns columns global_idx, sequence, sequence_raw, exp_pI, orig_part,
    source, length.  ``sequence`` is normalized (Z->Q, U->C, B->N) and unique.
    """
    all_df = pd.read_csv(RAW / "ipc_protein_all.csv")
    tr = pd.read_csv(RAW / "ipc_protein_75.csv").assign(orig_part="train75")
    te = pd.read_csv(RAW / "ipc_protein_25.csv").assign(orig_part="test581")
    part = pd.concat([tr, te], ignore_index=True)

    part["key"] = part["sequence"].map(normalize_sequence)
    all_df["key"] = all_df["sequence"].map(normalize_sequence)

    assert all_df["key"].is_unique, "duplicate sequences in IPC2 release"
    assert part["key"].is_unique, "duplicate sequences in official partition"

    merged = all_df.merge(part[["key", "orig_part"]], on="key", how="left")
    assert merged["orig_part"].notna().all(), "partition does not cover the release"

    merged = merged.rename(columns={"sequence": "sequence_raw"})
    merged["sequence"] = merged["key"]
    merged["length"] = merged["sequence"].str.len()
    merged["global_idx"] = np.arange(len(merged))

    out = merged[["global_idx", "sequence", "sequence_raw", "exp_pI",
                  "orig_part", "source", "length"]]
    return out.sort_values("global_idx").reset_index(drop=True)


def load_master() -> pd.DataFrame:
    """The master table written by ``scripts/build_dataset.py``."""
    return pd.read_csv(DERIVED / "dataset.csv")


def load_split(name: str = "pidb") -> pd.Series:
    """Map ``global_idx`` to 'train' / 'test'.

    ``pidb`` is the homology-controlled split used for model development and
    reporting.  ``ipc`` is the official 75/25 partition shipped with the IPC2
    release, kept for the IPC75-trained comparison.  Anything else is read as
    a CSV with columns ``global_idx, part`` (relative paths resolve against
    ``data/derived``).
    """
    if name == "ipc":
        part = load_master().set_index("global_idx")["orig_part"]
        return part.map({"train75": "train", "test581": "test"})
    path = Path(name)
    if path.suffix != ".csv":
        path = DERIVED / f"{name}_split.csv"
    elif not path.exists():
        path = DERIVED / path.name
    frame = pd.read_csv(path)
    assert {"global_idx", "part"} <= set(frame.columns), f"{path}: need global_idx, part"
    assert set(frame["part"]) <= {"train", "test"}, f"{path}: part must be train/test"
    return frame.set_index("global_idx")["part"]


def load_pidb_train() -> pd.DataFrame:
    """The 1,928 pIDB-train proteins with all master-table columns.

    Self-contained: sequence, sequence_raw, exp_pI, orig_part, source, length.
    """
    return pd.read_csv(DERIVED / "pidb_train.csv")


def load_pidb_test() -> pd.DataFrame:
    """The 396 pIDB-test (held-out) proteins with all master-table columns.

    Self-contained: sequence, sequence_raw, exp_pI, orig_part, source, length.
    """
    return pd.read_csv(DERIVED / "pidb_test.csv")


def load_pi_scale(name: str = "pidb") -> np.ndarray:
    """Nine fitted pKa values in ``gbms.DIMS`` order.

    ``pidb`` is the scale ESMpI builds on; ``ipc`` is the same fit on the
    official training partition, reported for comparison.
    """
    payload = json.loads((DERIVED / SCALE_FILES[name]).read_text(encoding="utf-8"))
    return np.array([payload["pka"][dim] for dim in DIMS], dtype=float)


def counts_of(frame: pd.DataFrame) -> np.ndarray:
    """Ionizable-group counts of every row, in ``gbms.DIMS`` order."""
    return count_ionizable(frame["sequence"].tolist())
