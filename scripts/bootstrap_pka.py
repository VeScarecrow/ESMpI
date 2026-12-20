# -*- coding: utf-8 -*-
"""Uncertainty of the fitted pKa scale, written to the frozen input folder.

Input   data/derived/{dataset,pidb_split}.csv
Output  data/external/frozen_uncertainty/bootstrap_pka_pIDB.csv
                                                 _summary.csv, _rmse.csv
                                          perm_pka_samples_pIDB.csv
                                          perm_pka_summary_pIDB.csv

Both experiments are expensive (the exchange run takes hours on four cores),
so their outputs ship with the repository and the figures read those files.
Rerunning overwrites them; the figures then change accordingly.

  boot  B=1000 bootstrap of the nine-pKa fit on the training partition, single
        start from the IPC2 vector, box [0, 14], no regularization.
  perm  1000 swaps of 396 random training proteins with the 396 held-out
        proteins, each refitted with the 13-start protocol.

The shipped CSVs are the archived run: they were produced with a 20-iteration
Newton pI solver, whereas this script uses the bisection root finder of
:mod:`gbms.scale`.  The two agree to 0.007 pH, so rerunning reproduces the
distribution to within Monte-Carlo error but not bit for bit.

Usage   python -m scripts.bootstrap_pka boot [n_boot]
        python -m scripts.bootstrap_pka perm [n_iter]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmpi.dataset import EXTERNAL, counts_of, load_master, load_split  # noqa: E402
from gbms import (DIMS, PKA_IPC2, bootstrap_scale, exchange_scale,  # noqa: E402
                  summarize_bootstrap, summarize_exchange)

FROZEN = EXTERNAL / "frozen_uncertainty"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=["boot", "perm"])
    parser.add_argument("n", nargs="?", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    frame = load_master()
    train = load_split("pidb").reindex(frame.global_idx).to_numpy() == "train"
    counts = counts_of(frame)
    y = frame.exp_pI.to_numpy(float)
    FROZEN.mkdir(parents=True, exist_ok=True)

    if args.experiment == "boot":
        run_bootstrap(counts[train], y[train], args.n, args.jobs)
    else:
        run_exchange(counts[train], y[train], counts[~train], y[~train],
                     args.n, args.jobs)


def run_bootstrap(counts, y, n_boot, n_jobs) -> None:
    result = bootstrap_scale(counts, y, n_boot=n_boot, n_jobs=n_jobs)
    pd.DataFrame(result["samples"], columns=DIMS).to_csv(
        FROZEN / "bootstrap_pka_pIDB.csv", index=False)
    pd.DataFrame({"boot": np.arange(n_boot),
                  "inb_rmse": result["in_bag_rmse"],
                  "oob_rmse": result["oob_rmse"]}).to_csv(
        FROZEN / "bootstrap_pka_pIDB_rmse.csv", index=False)
    summary = summarize_bootstrap(result["samples"], PKA_IPC2)
    summary.rename(columns={"reference": "ipc2"}).to_csv(
        FROZEN / "bootstrap_pka_pIDB_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


def run_exchange(counts_train, y_train, counts_test, y_test, n_iter, n_jobs) -> None:
    samples = exchange_scale(counts_train, y_train, counts_test, y_test,
                             n_iter=n_iter, n_jobs=n_jobs)
    samples.to_csv(FROZEN / "perm_pka_samples_pIDB.csv", index=False)
    summary = summarize_exchange(samples)
    summary.to_csv(FROZEN / "perm_pka_summary_pIDB.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
