# -*- coding: utf-8 -*-
"""Fit the nine pKa values to measured pI (GBMS).

Input   data/derived/dataset.csv, data/derived/pidb_split.csv
Output  data/derived/pka_gbms.json       fit on pIDB-train: the ESMpI baseline
        data/derived/pka_gbms_ipc.json   fit on the official IPC 75% partition
        results/tables/pka_scale.csv     IPC, IPC2 and GBMS side by side

Both fits use the same protocol: thirteen starts, bounds [0, 14], no
regularization.  ``--split ipc`` writes only the second scale.

Usage   python -m scripts.fit_pka_scale [--split pidb|ipc] [--jobs 4]
"""
from __future__ import annotations

import argparse
import decimal
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmpi.dataset import DERIVED, TABLES, counts_of, load_master, load_split  # noqa: E402
from gbms import DIMS, PKA_IPC1, PKA_IPC2, fit_scale  # noqa: E402

TWO_DP = decimal.Decimal("0.01")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="pidb", choices=["pidb", "ipc"])
    parser.add_argument("--jobs", type=int,
                        default=int(os.environ.get("GBMS_JOBS", 4)))
    args = parser.parse_args()

    frame = load_master()
    part = load_split(args.split)
    train = part.reindex(frame["global_idx"]).to_numpy() == "train"
    counts = counts_of(frame)
    y = frame["exp_pI"].to_numpy(float)

    pka, train_rmse = fit_scale(counts[train], y[train], n_jobs=args.jobs)
    name = "pka_gbms.json" if args.split == "pidb" else f"pka_gbms_{args.split}.json"
    (DERIVED / name).write_text(json.dumps(
        {"pka": dict(zip(DIMS, pka.tolist())), "train_rmse": train_rmse}, indent=2))

    if args.split == "pidb":
        write_scale_table(pka)

    print(f"[gbms] {args.split} train N={int(train.sum())}: train RMSE={train_rmse:.4f}")
    for dim, value in zip(DIMS, pka):
        print(f"       {dim:<6} {value:8.4f}")


def write_scale_table(pka) -> None:
    """IPC, IPC2 and the fitted GBMS scale, rounded half-up to two decimals."""
    side_chain = [2, 3, 4, 5, 6, 7, 8]
    columns = ["Asp", "Glu", "His", "Lys", "Cys", "Tyr", "Arg", "N-ter", "C-ter"]
    rows = []
    for label, scale in [("IPC", PKA_IPC1), ("IPC2", PKA_IPC2), ("GBMS", pka)]:
        values = [scale[i] for i in side_chain] + [scale[0], scale[1]]
        rows.append({"method": label, **dict(zip(columns, [
            float(decimal.Decimal(f"{v:.6f}").quantize(TWO_DP, decimal.ROUND_HALF_UP))
            for v in values]))})
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLES / "pka_scale.csv", index=False)


if __name__ == "__main__":
    main()
