# -*- coding: utf-8 -*-
"""Nested cross-validation of the pooling weights.

The seven weights that turn per-type embeddings into one feature vector are
chosen by an inner 5-fold search inside each of ten outer folds, so the outer
score never sees a weight tuned on its own validation rows.  The held-out test
partition is scored once, after the search is complete.

One combination (encoder, pKa scale) writes one CSV; rerunning skips finished
files, so a long sweep can be interrupted and resumed.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from gbms.scale import scale_slug

from . import model as M
from .baselines import BJELLQVIST_SIDE_CHAIN, PKA_ORDER, physical_baselines
from .dataset import DERIVED, load_master, load_split
from .embeddings import ENCODERS, ION, load_pertype, pool, slug

OUTER_FOLDS = 10
INNER_FOLDS = 5


@dataclass(frozen=True)
class Combo:
    encoder: str
    pka_set: str
    split: str
    starts: int
    sweeps: int
    raw: bool

    @property
    def tag(self):
        pka = "ESM_raw" if self.raw else scale_slug(self.pka_set)
        return f"{slug(self.encoder)}__{pka}"


def make_estimator(backend):
    if backend == "sklearn":
        return M.make_esm_svr()
    if backend == "cuml":
        try:
            from cuml.svm import SVR as CuSVR
        except ImportError as exc:
            raise ImportError(
                "The cuML backend requires a CUDA environment with cuml installed; "
                "use the sklearn backend otherwise.") from exc
        return Pipeline([("scaler", StandardScaler()),
                         ("svr", CuSVR(kernel="rbf", C=0.5, gamma="scale",
                                       epsilon=0.05))])
    raise ValueError(f"Unknown SVR backend: {backend}")


def learn_w(pt, cn, residual, y, sample_weight, indices, starts, sweeps, backend):
    """Select seven weights by inner 5-fold CV using training indices only."""
    r_sub = residual[indices]
    y_sub = y[indices]
    sw_sub = sample_weight[indices]
    base_sub = y_sub - r_sub
    splits = list(KFold(INNER_FOLDS, shuffle=True, random_state=M.KF_SEED).split(
        np.empty(len(indices))))

    def cv_of(w):
        X = pool(pt, cn, w)[indices]
        oof = np.zeros(len(indices))
        for fit, val in splits:
            est = make_estimator(backend)
            est.fit(X[fit], r_sub[fit], svr__sample_weight=sw_sub[fit])
            oof[val] = np.asarray(est.predict(X[val]))
        return M.rmse(y_sub, base_sub + oof)

    median = float(np.median(y_sub))
    initial = [
        np.ones(7),
        BJELLQVIST_SIDE_CHAIN / BJELLQVIST_SIDE_CHAIN.sum(),
        1.0 / np.abs(BJELLQVIST_SIDE_CHAIN - median),
        np.random.RandomState(42).uniform(0.01, 2.0, 7),
        np.random.RandomState(123).uniform(0.01, 2.0, 7),
        np.random.RandomState(777).uniform(0.01, 2.0, 7),
    ]
    best_cv, best_w = np.inf, None
    for w0 in initial[:starts]:
        w = w0.astype(float).copy()
        current = cv_of(w)
        for _ in range(sweeps):
            improved = False
            for residue in range(7):
                for factor in (0.25, 0.5, 2.0, 4.0):
                    candidate = w.copy()
                    candidate[residue] = float(np.clip(w[residue] * factor, 0.005, 20.0))
                    if abs(candidate[residue] - w[residue]) < 1e-12:
                        continue
                    score = cv_of(candidate)
                    if score < current - 1e-5:
                        w, current, improved = candidate, score, True
            if not improved:
                break
        if current < best_cv:
            best_cv, best_w = current, w.copy()
    return best_w, best_cv


def run_combo(combo, output_dir, backend):
    """Run one resumable combination and write summary plus per-fold CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / f"{combo.tag}.csv"
    if out.exists():
        return f"skip {combo.encoder} / {combo.pka_set}"
    started = time.time()
    try:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        df = load_master()
        seqs = df.sequence.tolist()
        sequence_index = {seq: i for i, seq in enumerate(seqs)}
        y = df.exp_pI.to_numpy(float)
        part = load_split(combo.split).reindex(df.global_idx).to_numpy()
        train = np.where(part == "train")[0]
        test = np.where(part == "test")[0]
        pt, cn = load_pertype(combo.encoder, seqs, sequence_index)
        base = (np.zeros(len(df), dtype=np.float64) if combo.raw
                else physical_baselines(df)[combo.pka_set])
        residual = y - base
        sample_weight = M.sample_weight(y)

        oof = np.zeros(len(train))
        fold_rows = []
        outer = KFold(OUTER_FOLDS, shuffle=True, random_state=M.KF_SEED)
        for fold, (fit, val) in enumerate(outer.split(train)):
            fit_idx, val_idx = train[fit], train[val]
            w, inner_cv = learn_w(pt, cn, residual, y, sample_weight, fit_idx,
                                  combo.starts, combo.sweeps, backend)
            X = pool(pt, cn, w)
            est = make_estimator(backend)
            est.fit(X[fit_idx], residual[fit_idx],
                    svr__sample_weight=sample_weight[fit_idx])
            pred = base[val_idx] + np.asarray(est.predict(X[val_idx]))
            oof[val] = pred
            fold_rmse = M.rmse(y[val_idx], pred)
            fold_rows.append(dict(fold=fold, inner_cv=inner_cv, fold_rmse=fold_rmse,
                                  **{f"w_{t}": w[i] for i, t in enumerate(ION)}))
            print(f"[weights] {combo.encoder:<10} {combo.pka_set:<18} "
                  f"fold {fold + 1:2d}/{OUTER_FOLDS} inner_cv={inner_cv:.4f} "
                  f"fold_rmse={fold_rmse:.4f}", flush=True)

        cv_metrics = M.metrics(y[train], oof)
        final_w, full_search = learn_w(pt, cn, residual, y, sample_weight, train,
                                       combo.starts, combo.sweeps, backend)
        X = pool(pt, cn, final_w)
        est = make_estimator(backend)
        est.fit(X[train], residual[train], svr__sample_weight=sample_weight[train])
        test_metrics = M.metrics(
            y[test], base[test] + np.asarray(est.predict(X[test])))

        summary = dict(
            encoder=combo.encoder, pka_set=combo.pka_set, split=combo.split,
            outer_folds=OUTER_FOLDS, inner_folds=INNER_FOLDS,
            starts=combo.starts, sweeps=combo.sweeps,
            cv10_rmse=cv_metrics["RMSE"], cv10_mae=cv_metrics["MAE"],
            cv10_r2=cv_metrics["R2"], cv10_outlier=cv_metrics["outlier_rate"],
            cv_full_search=full_search,
            test_rmse=test_metrics["RMSE"], test_mae=test_metrics["MAE"],
            test_r2=test_metrics["R2"], test_outlier=test_metrics["outlier_rate"],
            **{f"w_{t}": final_w[i] for i, t in enumerate(ION)})
        pd.DataFrame([summary]).to_csv(out, index=False)
        pd.DataFrame(fold_rows).to_csv(output_dir / f"{combo.tag}__folds.csv", index=False)
        hours = (time.time() - started) / 3600
        return (f"done {combo.encoder} / {combo.pka_set}: "
                f"CV10={cv_metrics['RMSE']:.4f} test={test_metrics['RMSE']:.4f} "
                f"[{hours:.2f} h]")
    except Exception as exc:  # keep other independent combinations running
        return f"FAIL {combo.encoder} / {combo.pka_set}: {exc}\n{traceback.format_exc()}"


def run_cli(backend):
    """Command-line entry point shared by the CPU and GPU wrapper scripts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="pidb")
    parser.add_argument("--jobs", type=int, default=5 if backend == "sklearn" else 1)
    parser.add_argument("--starts", type=int, default=6)
    parser.add_argument("--sweeps", type=int, default=2)
    parser.add_argument("--encoder", action="append", default=None)
    parser.add_argument("--pka", action="append", default=None)
    parser.add_argument("--raw", action="store_true",
                        help="direct ESM-SVR control with no physical baseline")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="override the backend-specific result directory")
    args = parser.parse_args()
    if min(args.jobs, args.starts, args.sweeps) < 1:
        parser.error("--jobs, --starts and --sweeps must be positive")

    encoders = args.encoder or ENCODERS
    pka_sets = ["ESM_raw"] if args.raw else (args.pka or PKA_ORDER)
    combos = [Combo(e, p, args.split, args.starts, args.sweeps, args.raw)
              for e in encoders for p in pka_sets]
    output_dir = args.output_dir or DERIVED / "nested_cv"
    combos = [c for c in combos if not (output_dir / f"{c.tag}.csv").exists()]
    print(f"[weights] nested {OUTER_FOLDS}-fold x inner {INNER_FOLDS}-fold: "
          f"{len(combos)} combos pending, jobs={args.jobs}, starts={args.starts}, "
          f"sweeps={args.sweeps}", flush=True)
    if not combos:
        return

    started = time.time()
    worker = partial(run_combo, output_dir=output_dir, backend=backend)
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(worker, combo) for combo in combos]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"[weights {i}/{len(combos)}] {future.result()}", flush=True)
            print(f"[weights] elapsed {(time.time() - started) / 3600:.2f} h",
                  flush=True)
    print(f"[weights] finished in {(time.time() - started) / 60:.1f} min",
          flush=True)


def run_cuml_cli():
    mp.set_start_method("spawn", force=True)
    run_cli("cuml")
