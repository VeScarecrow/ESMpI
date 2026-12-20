# -*- coding: utf-8 -*-
"""Command line for ESMpI.

    python -m esmpi KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQ
    python -m esmpi predict --fasta proteins.fa --out predictions.csv
    python -m esmpi check                # score the bundled test partition

``predict`` is the default command and also reads a CSV with ``--csv``.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .dataset import TABLES
from .predict import ESMpI, has_torch

TOLERANCE = 5e-4  # refits differ from the stored metrics only by BLAS threading


def read_fasta(path):
    """Sequences of a FASTA file, one string per record."""
    sequences, current = [], []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if current:
                    sequences.append("".join(current))
                    current = []
            elif line:
                current.append(line)
    if current:
        sequences.append("".join(current))
    return sequences


def cmd_predict(args):
    if args.fasta:
        sequences = read_fasta(args.fasta)
    elif args.csv:
        sequences = pd.read_csv(args.csv)["sequence"].astype(str).tolist()
    else:
        sequences = args.sequences
    if not sequences:
        raise SystemExit("give sequences, --fasta or --csv")

    frame = ESMpI.load().predict_frame(sequences)
    if args.out:
        frame.to_csv(args.out, index=False)
        print(f"wrote {len(frame)} predictions -> {args.out}")
    else:
        with pd.option_context("display.width", 200, "display.max_rows", None):
            print(frame.to_string(index=False))
    if frame["ESMpI_pI"].isna().any() and not has_torch():
        print("note: sequences outside the bundled dataset need torch + transformers "
              "for an ESMpI prediction; only the physical baselines are reported.",
              file=sys.stderr)
    return 0


def cmd_check(args):
    """Recompute the held-out score and compare it with the stored table."""
    metrics = ESMpI.load().test_metrics()
    print(f"ESMpI on the held-out partition: RMSE={metrics['RMSE']:.4f} "
          f"MAE={metrics['MAE']:.4f} R2={metrics['R2']:.4f}")

    stored = TABLES / "esmpi_metrics.csv"
    if not stored.exists():
        print(f"{stored} not found; run scripts/train_esmpi.py first")
        return 0
    row = pd.read_csv(stored).set_index("method").loc["ESMpI"]
    gap = abs(metrics["RMSE"] - float(row["RMSE"]))
    print(f"stored in {stored.name}: RMSE={float(row['RMSE']):.4f}")
    print("match" if gap < TOLERANCE else f"MISMATCH ({gap:.1e})")
    return 0 if gap < TOLERANCE else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in ("predict", "check", "-h", "--help"):
        argv.insert(0, "predict")

    parser = argparse.ArgumentParser(prog="python -m esmpi", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    predict = sub.add_parser("predict", help="predict pI for sequences")
    predict.add_argument("sequences", nargs="*")
    predict.add_argument("--fasta", help="FASTA file to read sequences from")
    predict.add_argument("--csv", help="CSV file with a 'sequence' column")
    predict.add_argument("--out", help="write predictions to this CSV")
    predict.set_defaults(func=cmd_predict)

    check = sub.add_parser("check", help="reproduce the held-out test score")
    check.set_defaults(func=cmd_check)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
