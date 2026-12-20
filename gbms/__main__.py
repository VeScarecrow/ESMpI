# -*- coding: utf-8 -*-
"""Command line for the GBMS scale.

    python -m gbms fit --csv proteins.csv --out scale.json
    python -m gbms bootstrap --csv proteins.csv --n-boot 1000 --out-dir boot/

The CSV needs a sequence column and a measured pI column (``sequence`` and
``pI`` by default; override with ``--sequence-col`` / ``--pi-col``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .bootstrap import bootstrap_scale, summarize_bootstrap
from .fit import fit_scale
from .scale import DIMS, count_ionizable, normalize_sequence


def _load(path, sequence_col, pi_col):
    frame = pd.read_csv(path)
    missing = {sequence_col, pi_col} - set(frame.columns)
    if missing:
        raise SystemExit(f"{path}: missing column(s) {sorted(missing)}")
    seqs = [normalize_sequence(s) for s in frame[sequence_col].astype(str)]
    return count_ionizable(seqs), frame[pi_col].to_numpy(float)


def cmd_fit(args):
    counts, y = _load(args.csv, args.sequence_col, args.pi_col)
    pka, rmse = fit_scale(counts, y, n_jobs=args.jobs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"pka": dict(zip(DIMS, pka.tolist())), "train_rmse": rmse}, indent=2))
    print(f"N={len(y)}  train RMSE={rmse:.4f}  -> {args.out}")
    for dim, value in zip(DIMS, pka):
        print(f"  {dim:<6} {value:8.4f}")
    return 0


def cmd_bootstrap(args):
    counts, y = _load(args.csv, args.sequence_col, args.pi_col)
    result = bootstrap_scale(counts, y, n_boot=args.n_boot, n_jobs=args.jobs)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result["samples"], columns=DIMS).to_csv(out / "samples.csv", index=False)
    pd.DataFrame({"boot": np.arange(args.n_boot),
                  "in_bag_rmse": result["in_bag_rmse"],
                  "oob_rmse": result["oob_rmse"]}).to_csv(
        out / "rmse.csv", index=False)
    summary = summarize_bootstrap(result["samples"])
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(f"-> {out}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m gbms",
        description="Fit a nine-parameter pKa scale to measured pI values.",
        epilog="example: python -m gbms fit --csv proteins.csv --out scale.json")
    sub = parser.add_subparsers(dest="command", required=True)

    fit = sub.add_parser("fit", help="fit the nine pKa values")
    fit.add_argument("--csv", required=True, help="table with sequences and measured pI")
    fit.add_argument("--out", default="pka_scale.json")
    fit.add_argument("--jobs", type=int, default=1)
    fit.add_argument("--sequence-col", default="sequence")
    fit.add_argument("--pi-col", default="pI")
    fit.set_defaults(func=cmd_fit)

    boot = sub.add_parser("bootstrap", help="bootstrap the fitted scale")
    boot.add_argument("--csv", required=True)
    boot.add_argument("--out-dir", default="bootstrap")
    boot.add_argument("--n-boot", type=int, default=1000)
    boot.add_argument("--jobs", type=int, default=4)
    boot.add_argument("--sequence-col", default="sequence")
    boot.add_argument("--pi-col", default="pI")
    boot.set_defaults(func=cmd_bootstrap)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
