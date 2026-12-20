# -*- coding: utf-8 -*-
"""How uncertain is a fitted pKa scale?

Two experiments, both refitting the nine pKa values many times:

``bootstrap_scale``
    resample the training proteins with replacement, refit, and record the
    fitted scale.  The spread of the resampled scales is the uncertainty of
    the parameters; out-of-bag proteins give an honest RMSE per replicate.

``exchange_scale``
    swap a random subset of training proteins for the same number of held-out
    proteins and refit.  This asks how much the scale would move if the
    partition had been drawn differently.

Both are embarrassingly parallel and seeded, so a rerun reproduces the same
samples on any machine with the same core count.
"""
from __future__ import annotations

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .fit import default_starts, fit_scale
from .scale import DIMS, PKA_IPC2, solve_pi

BOOT_SEED = 20240917
SWAP_SEED = 20260927

_WORK = {}


def _bootstrap_one(args):
    b, idx = args
    counts, y = _WORK["counts"], _WORK["y"]
    pka, rmse = fit_scale(counts[idx], y[idx], [PKA_IPC2.copy()])
    in_bag = np.ones(len(y), bool)
    in_bag[np.unique(idx)] = False
    oob = (float(np.sqrt(np.mean((solve_pi(pka, counts[in_bag]) - y[in_bag]) ** 2)))
           if in_bag.any() else np.nan)
    return b, pka, rmse, oob


def bootstrap_scale(counts, y, n_boot=1000, seed=BOOT_SEED, n_jobs=4,
                    log_every=50):
    """Resample ``(counts, y)`` with replacement and refit the scale.

    Returns a dict with ``samples`` (n_boot x 9), ``in_bag_rmse`` and
    ``oob_rmse`` (NaN when a replicate covers every protein).
    """
    counts = np.asarray(counts, float)
    y = np.asarray(y, float)
    n = len(y)
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, n, n) for _ in range(n_boot)]

    samples = np.zeros((n_boot, 9))
    in_bag = np.zeros(n_boot)
    oob = np.full(n_boot, np.nan)
    started = time.time()
    with Pool(n_jobs, initializer=_bootstrap_init, initargs=(counts, y)) as pool:
        for b, pka, rmse, oob_rmse in pool.imap_unordered(
                _bootstrap_one, list(enumerate(draws))):
            samples[b], in_bag[b], oob[b] = pka, rmse, oob_rmse
            if log_every and (b + 1) % log_every == 0:
                print(f"  {b + 1}/{n_boot} [{time.time() - started:.0f}s]",
                      flush=True)
    return {"samples": samples, "in_bag_rmse": in_bag, "oob_rmse": oob}


def _bootstrap_init(counts, y):
    _WORK.update(counts=counts, y=y)


def summarize_bootstrap(samples, reference=PKA_IPC2) -> pd.DataFrame:
    """Per-dimension mean, bootstrap SD, 95% interval and bound pile-up."""
    samples = np.asarray(samples, float)
    rows = []
    for j, dim in enumerate(DIMS):
        column = samples[:, j]
        rows.append({"dim": dim, "mean": column.mean(),
                     "std": column.std(ddof=1),
                     "ci_lo": np.percentile(column, 2.5),
                     "ci_hi": np.percentile(column, 97.5),
                     "pile0": float(np.mean(np.abs(column) < 1e-6)),
                     "pile14": float(np.mean(np.abs(column - 14.0) < 1e-6)),
                     "reference": float(reference[j])})
    return pd.DataFrame(rows)


def _exchange_one(args):
    i, seed = args
    rng = np.random.default_rng(seed)
    counts_train, y_train = _WORK["counts_train"], _WORK["y_train"]
    counts_other, y_other = _WORK["counts_other"], _WORK["y_other"]
    keep = np.ones(len(y_train), bool)
    keep[rng.choice(len(y_train), size=len(y_other), replace=False)] = False
    counts = np.vstack([counts_train[keep], counts_other])
    y = np.concatenate([y_train[keep], y_other])
    pka, rmse = fit_scale(counts, y, default_starts(seed=seed))
    return i, pka, rmse


def _exchange_init(counts_train, y_train, counts_other, y_other):
    _WORK.update(counts_train=counts_train, y_train=y_train,
                 counts_other=counts_other, y_other=y_other)


def exchange_scale(counts_train, y_train, counts_other, y_other, n_iter=1000,
                   seed=SWAP_SEED, n_jobs=4, log_every=10) -> pd.DataFrame:
    """Refit the scale after swapping held-out proteins into the training set.

    Returns one row per iteration: ``iter``, ``rmse`` and the nine values.
    """
    counts_train = np.asarray(counts_train, float)
    y_train = np.asarray(y_train, float)
    counts_other = np.asarray(counts_other, float)
    y_other = np.asarray(y_other, float)
    seeds = np.random.default_rng(seed).integers(0, 2 ** 31 - 1, n_iter)

    fits = [None] * n_iter
    started = time.time()
    with Pool(n_jobs, initializer=_exchange_init,
              initargs=(counts_train, y_train, counts_other, y_other)) as pool:
        for i, pka, rmse in pool.imap_unordered(
                _exchange_one, [(i, int(seeds[i])) for i in range(n_iter)]):
            fits[i] = (pka, rmse)
            if log_every and (i + 1) % log_every == 0:
                print(f"  {i + 1}/{n_iter} [{time.time() - started:.0f}s]",
                      flush=True)
    return pd.DataFrame([{"iter": i, "rmse": rmse, **dict(zip(DIMS, pka))}
                         for i, (pka, rmse) in enumerate(fits) if pka is not None])


def summarize_exchange(samples: pd.DataFrame) -> pd.DataFrame:
    """Per-dimension mean, SD, 95% interval and median of the exchanged fits."""
    return pd.DataFrame([
        {"dim": dim, "mean": samples[dim].mean(), "std": samples[dim].std(ddof=1),
         "ci_lo": np.percentile(samples[dim], 2.5),
         "ci_hi": np.percentile(samples[dim], 97.5),
         "median": np.median(samples[dim])}
        for dim in DIMS])
