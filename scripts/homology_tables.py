# -*- coding: utf-8 -*-
"""Bin the maximum sequence identity of each evaluation set.

Every evaluation set is compared against the reference pool that the split
protocol controlled for; each protein is binned by its maximum identity to any
member of that pool (the scan is ``scripts/homology_scan.py``).

  homology_ipc25_to_ipc75      IPC_protein_25 vs IPC_protein_75 (leakage motive)
  homology_pidb_test_to_train  pIDB-test vs pIDB-train (split purity)
  homology_pidb_test_to_ipc75  pIDB-test vs IPC_protein_75 (IPC75-trained caveat)

Input   data/derived/homology_max_identity.csv
Output  results/tables/homology_{ipc25_to_ipc75,pidb_test_to_train,
        pidb_test_to_ipc75}.csv

The bin counts are pinned to the values produced with the global
Needleman-Wunsch caliber of :mod:`esmpi.homology`; an earlier, fragment-tolerant
identity (matches over the shorter sequence) gives different numbers.  A change
in the alignment protocol, the split or the query set has to show up as an
error here rather than as a silent shift of a checked number.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmpi.dataset import DERIVED, TABLES  # noqa: E402

# (label, lower, upper); upper is exclusive except for the 100% bin.
BINS = [
    ("100", 1.0, 1.0000001),
    ("[90, 100)", 0.9, 1.0),
    ("[80, 90)", 0.8, 0.9),
    ("[70, 80)", 0.7, 0.8),
    ("[60, 70)", 0.6, 0.7),
    ("[50, 60)", 0.5, 0.6),
    ("[40, 50)", 0.4, 0.5),
    ("[30, 40)", 0.3, 0.4),
    ("[20, 30)", 0.2, 0.3),
    ("[0, 20)", -1.0, 0.2),
]

# Expected bin counts per output stem: a guard against drift in the alignment
# protocol, the split or the query set.
TARGETS = {
    "homology_ipc25_to_ipc75": ("ipc25_to_ipc75",
                                [0, 56, 36, 20, 41, 57, 49, 62, 236, 24]),
    "homology_pidb_test_to_train": ("pidb_test_to_train",
                                    [0, 0, 0, 0, 0, 0, 0, 0, 367, 29]),
    "homology_pidb_test_to_ipc75": ("pidb_test_to_ipc75",
                                    [302, 23, 8, 8, 11, 19, 10, 13, 2, 0]),
}


def bin_max_identity(values: np.ndarray) -> pd.DataFrame:
    """Count proteins per identity bin and cumulatively from the top bin down."""
    values = np.asarray(values, float)
    n = len(values)
    counts = []
    for _, lo, hi in BINS:
        if lo < 0:                       # below the lowest cut: no partner >=20%
            counts.append(int((values < 0.2).sum()))
        elif lo >= 1.0:                  # identical proteins
            counts.append(int((values >= 1.0).sum()))
        else:
            counts.append(int(((values >= lo) & (values < hi)).sum()))
    cum = np.cumsum(counts)
    return pd.DataFrame({"bin": [b[0] for b in BINS], "n": counts,
                         "cumulative_n": cum,
                         "cumulative_pct": np.round(100.0 * cum / n, 1)})


def main() -> None:
    table = pd.read_csv(DERIVED / "homology_max_identity.csv")
    TABLES.mkdir(parents=True, exist_ok=True)
    for stem, (label, expected) in TARGETS.items():
        sub = table[table.comparison == label]
        out = bin_max_identity(sub.max_identity.to_numpy())
        out.to_csv(TABLES / f"{stem}.csv", index=False)

        if out.n.tolist() != expected:
            raise ValueError(f"{stem}: bin counts {out.n.tolist()} diverge from "
                             f"the corrected {expected}")
        if label == "pidb_test_to_train" and (sub.guard_identity >= 0.30).any():
            raise ValueError("pIDB-test/pIDB-train pair reaches 30% identity")
        print(f"[homology] {stem}: n={len(sub)}, "
              f"max identity {sub.max_identity.max():.4f} "
              f"(co-optimal bound {sub.guard_identity.max():.4f})")
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
