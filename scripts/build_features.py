# -*- coding: utf-8 -*-
"""Build the 149-descriptor table for every protein in the dataset.

Input   data/derived/dataset.csv, data/derived/pka_gbms.json
Output  data/derived/features.csv

Columns: nineteen literature pI values, the GBMS pI, and 129 descriptors
(dispersion between scales, composition, terminals, charge grid, buffer
capacity).  The nineteen pI values match the input of the official
IPC2.protein.svr.19 model bit for bit.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmpi.dataset import DERIVED, load_master, load_pi_scale  # noqa: E402
from esmpi.features import build_feature_table  # noqa: E402


def main() -> None:
    df = load_master()
    pka = load_pi_scale("pidb")

    feats, F19 = build_feature_table(df["sequence"].tolist(), pka)
    out = pd.concat([df[["global_idx", "sequence", "exp_pI"]],
                     feats.reset_index(drop=True)], axis=1)

    assert len(out) == 2324
    assert out.shape[1] == 3 + 149, out.shape
    assert np.isfinite(out.iloc[:, 3:].to_numpy(float)).all()
    assert (F19.min() > 0).all() and (F19.max() < 14).all()

    out.to_csv(DERIVED / "features.csv", index=False)
    print(f"[features] {out.shape} -> data/derived/features.csv")
    print(f"     F19 range [{F19.min():.2f}, {F19.max():.2f}]  "
          f"pI_our range [{out.pI_our.min():.2f}, {out.pI_our.max():.2f}]")


if __name__ == "__main__":
    main()
