# -*- coding: utf-8 -*-
"""Merge and validate the nested-CV weight search into one table.

Input   data/derived/nested_cv/*.csv    one summary CSV per (encoder, pKa scale)
Output  results/tables/encoder_grid.csv    every combination, sorted
        results/tables/pooling_weights.csv  weights of the reported model

Model selection uses only ``cv10_rmse``; the held-out metrics are exported for
reporting and never used to choose a pKa scale.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from esmpi.baselines import PKA_ORDER  # noqa: E402
from esmpi.dataset import DERIVED, TABLES  # noqa: E402
from esmpi.embeddings import ENCODERS, ION  # noqa: E402

METRICS = ["cv10_rmse", "cv10_mae", "cv10_r2", "cv10_outlier",
           "test_rmse", "test_mae", "test_r2", "test_outlier"]
WEIGHTS = [f"w_{t}" for t in ION]


def read_results(directory):
    """Read, validate and deterministically de-duplicate combination CSVs."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Result directory not found: {directory}")
    selected = {}
    for path in sorted(directory.glob("*.csv")):
        if path.name.endswith("__folds.csv"):
            continue
        frame = pd.read_csv(path)
        if len(frame) != 1:
            raise ValueError(f"{path}: expected one summary row")
        row = frame.iloc[0]
        key = (row["encoder"], row["pka_set"])
        required = {"split", "outer_folds", "inner_folds", "starts", "sweeps",
                    *METRICS, *WEIGHTS}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        if row["split"] != "pidb" or (row["outer_folds"], row["inner_folds"],
                                      row["starts"], row["sweeps"]) != (10, 5, 6, 2):
            raise ValueError(f"{path}: unexpected validation protocol")
        values = row[[*METRICS, *WEIGHTS]].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: non-finite result")
        weights = row[WEIGHTS].astype(float)
        if not ((0.005 <= weights) & (weights <= 20.0)).all():
            raise ValueError(f"{path}: learned weight outside bounds")

        if key in selected:
            previous = selected[key]
            if (abs(previous.cv10_rmse - row.cv10_rmse) > 1e-4 or
                    abs(previous.test_rmse - row.test_rmse) > 2e-3):
                raise ValueError(f"Inconsistent duplicate for {key}: {path}")
            continue
        selected[key] = row.copy()
    if not selected:
        raise ValueError("No summary CSVs found")
    return pd.DataFrame(selected.values())


def main():
    frame = read_results(DERIVED / "nested_cv")
    # The sweep also covers the raw-ESM control (no pKa baseline, six
    # combinations).  It is not part of the comparison grid and is dropped
    # here; the __folds files keep the full record on disk.
    raw = frame[frame.pka_set == "ESM_raw"]
    assert len(raw) == len(ENCODERS), "raw-ESM control rows changed"
    frame = frame[frame.pka_set != "ESM_raw"].copy()
    expected = {(e, p) for e in ENCODERS for p in PKA_ORDER}
    observed = set(zip(frame.encoder, frame.pka_set))
    if expected - observed or observed - expected:
        raise ValueError(f"Grid mismatch: missing={sorted(expected - observed)}, "
                         f"unexpected={sorted(observed - expected)}")
    if len(frame) != 114:
        raise AssertionError(f"Expected 114 combinations, found {len(frame)}")

    frame = frame.copy()
    frame["encoder"] = pd.Categorical(frame.encoder, ENCODERS, ordered=True)
    frame["pka_set"] = pd.Categorical(frame.pka_set, PKA_ORDER, ordered=True)
    frame = frame.sort_values(["encoder", "pka_set"]).reset_index(drop=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES / "encoder_grid.csv", index=False)

    # The weights the reported ESMpI actually uses.
    winner = frame[(frame.encoder == "ESM2-150M")
                   & (frame.pka_set == "GBMS (pIDB)")]
    assert len(winner) == 1
    pd.DataFrame({"Residue type": list(ION),
                  "Weight": winner[WEIGHTS].iloc[0].to_numpy(float).round(4)}
                 ).to_csv(TABLES / "pooling_weights.csv", index=False)
    print(f"[weights] validated and exported {len(frame)} combinations; "
          f"winner weights -> pooling_weights.csv")


if __name__ == "__main__":
    main()
