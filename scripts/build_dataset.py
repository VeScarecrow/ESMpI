# -*- coding: utf-8 -*-
"""Build the master protein table (2,324 rows) from the raw IPC2 release.

Input   data/raw/ipc_protein_all.csv     IPC2 release, with PIP-DB/SWISS source label
        data/raw/ipc_protein_75.csv      official training partition
        data/raw/ipc_protein_25.csv      official test partition
Output  data/derived/dataset.csv         global_idx, sequence, exp_pI, orig_part, source, length

The assertions are provenance checks: if one fails, the raw inputs are not the
ones the rest of the pipeline was built on.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmpi.dataset import DERIVED, build_master  # noqa: E402


def main() -> None:
    df = build_master()

    assert len(df) == 2324, len(df)
    assert df["sequence"].is_unique
    assert df["exp_pI"].between(1.0, 13.0).all(), "pI outside the reported range"
    assert (df["length"] > 0).all()

    part = df["orig_part"].value_counts().to_dict()
    src = df["source"].value_counts().to_dict()
    assert part == {"train75": 1743, "test581": 581}, part
    assert src == {"PIP-DB": 1380, "SWISS-2DPAGE": 944}, src
    assert int(df["sequence"].str.contains(r"[^ACDEFGHIKLMNPQRSTVWYX]").sum()) == 0

    DERIVED.mkdir(parents=True, exist_ok=True)
    out = DERIVED / "dataset.csv"
    df.to_csv(out, index=False)

    print(f"[dataset] {out.relative_to(DERIVED.parents[1])}")
    print(f"     N={len(df)}  partition={part}  source={src}")
    print(f"     pI range [{df.exp_pI.min():.2f}, {df.exp_pI.max():.2f}]"
          f"  length [{df.length.min()}, {df.length.max()}]")


if __name__ == "__main__":
    main()
