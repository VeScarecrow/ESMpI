# -*- coding: utf-8 -*-
"""Persist the fitted ESMpI model so later evaluations need no retraining.

The bundle holds the fitted StandardScaler + RBF-SVR pipeline, the seven
pooling weights, the pKa scale name and the validation protocol;
``esmpi.bundle.predict_pI`` applies it to any protein set that has per-type
embeddings.

Output  data/derived/models/esm2150m__GBMS_pIDB.joblib   (the reported model)

Usage   python -m scripts.export_models            # reported configuration only
        python -m scripts.export_models --all      # every nested-CV combination
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from esmpi import model as M  # noqa: E402
from esmpi.baselines import physical_baselines  # noqa: E402
from esmpi.dataset import DERIVED, load_master, load_split  # noqa: E402
from esmpi.embeddings import ION, load_pertype, pool, slug  # noqa: E402
from gbms.scale import scale_slug  # noqa: E402

RESULTS = DERIVED / "nested_cv"
MODELS = DERIVED / "models"
DEFAULT = ("ESM2-150M", "GBMS (pIDB)")
# Refits reproduce the stored test RMSE to ~1e-5; the gap is BLAS threading
# noise, so 1e-4 is a safe guard against a real mismatch.
TOLERANCE = 1e-4


def tag_of(encoder, pka_set):
    return f"{slug(encoder)}__{scale_slug(pka_set)}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true",
                        help="persist all nested-CV combinations, not just the reported model")
    args = parser.parse_args()

    df = load_master()
    seqs = df.sequence.tolist()
    sequence_index = {s: i for i, s in enumerate(seqs)}
    y = df.exp_pI.to_numpy(float)
    part = load_split("pidb").reindex(df.global_idx).to_numpy()
    train, test = np.where(part == "train")[0], np.where(part == "test")[0]
    sample_weight = M.sample_weight(y)
    baselines = physical_baselines(df)

    if args.all:
        configs = []
        for path in sorted(RESULTS.glob("*.csv")):
            if path.name.endswith("__folds.csv"):
                continue
            frame = pd.read_csv(path)
            configs.append((frame.encoder.iloc[0], frame.pka_set.iloc[0], frame.iloc[0]))
    else:
        row = pd.read_csv(RESULTS / f"{tag_of(*DEFAULT)}.csv").iloc[0]
        configs = [(DEFAULT[0], DEFAULT[1], row)]

    MODELS.mkdir(parents=True, exist_ok=True)
    print(f"[export] fitting and saving {len(configs)} model(s) to {MODELS}")
    current, pt, cn = None, None, None
    for encoder, pka_set, row in configs:
        if encoder != current:
            pt, cn = load_pertype(encoder, seqs, sequence_index)
            current = encoder
        base = np.zeros(len(df)) if pka_set == "ESM_raw" else baselines[pka_set]
        weights = np.array([getattr(row, f"w_{t}") for t in ION], dtype=float)
        X = pool(pt, cn, weights)
        est = M.make_esm_svr()
        est.fit(X[train], (y - base)[train], svr__sample_weight=sample_weight[train])

        repro = M.rmse(y[test], base[test] + np.asarray(est.predict(X[test])))
        if abs(repro - row.test_rmse) > TOLERANCE:
            raise ValueError(f"{encoder} / {pka_set}: test {repro} != "
                             f"stored {row.test_rmse}")

        bundle = {"encoder": encoder, "pka_set": pka_set, "split": "pidb",
                  "weights": weights, "pipeline": est,
                  "cv10_rmse": float(row.cv10_rmse),
                  "test_rmse": float(row.test_rmse),
                  "outer_folds": 10, "inner_folds": 5,
                  "starts": int(row.starts), "sweeps": int(row.sweeps)}
        path = MODELS / f"{tag_of(encoder, pka_set)}.joblib"
        joblib.dump(bundle, path, compress=3)
        print(f"[export] {path.name:<32} test RMSE {repro:.4f}  "
              f"{path.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
