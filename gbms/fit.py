# -*- coding: utf-8 -*-
"""Fit the nine pKa values to measured pI data.

The fit is a multi-start bound-constrained least-squares problem

    minimize  sqrt( mean( (pI_HH(pKa, counts) - pI_measured)^2 ) )
    subject to 0 <= pKa_i <= 14

solved with ``scipy.optimize.least_squares`` (trust-region reflective) using
the analytic gradient of :func:`gbms.scale.solve_pi`.  Several starts guard
against the local minima that the charge balance produces when a group type is
rare; the start with the lowest residual wins, and ties go to the earliest
start so the result does not depend on scheduling.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .scale import PKA_IPC1, PKA_IPC2, SCALES, solve_pi, solve_pi_with_gradient

SEED = 20261012
RANDOM_STARTS = 10


def latin_hypercube(n, dim=9, seed=0):
    """``n`` points in [1, 14]^dim with one sample per stratification cell."""
    rng = np.random.default_rng(seed)
    u = (np.argsort(rng.random((n, dim)), axis=0) + rng.random((n, dim))) / n
    return 1.0 + 13.0 * u


def default_starts(seed=SEED, n_random=RANDOM_STARTS):
    """The 13 starts used for every reported scale.

    Three informative priors (Thurlkill, IPC, IPC2) plus Latin-hypercube
    samples over the box.  Fixed seeds keep the fit reproducible.
    """
    return [SCALES["Thurlkill"].copy(), PKA_IPC1.copy(), PKA_IPC2.copy()] + list(
        latin_hypercube(n_random, seed=seed))


def _fit_one_start(task):
    """One start of the multi-start fit (module-level so pools can pickle it)."""
    x0, counts, y, bounds = task

    def residual(pka):
        return solve_pi(pka, counts) - y

    def jacobian(pka):
        return solve_pi_with_gradient(pka, counts)[1]

    result = least_squares(residual, np.asarray(x0, float), jac=jacobian,
                           bounds=bounds, method="trf", xtol=1e-12, ftol=1e-12,
                           gtol=1e-12, max_nfev=500)
    return float(np.sqrt(np.mean(result.fun ** 2))), result.x.copy()

def fit_scale(counts, y, starts=None, bounds=(0.0, 14.0), n_jobs=1):
    """Fit the nine pKa values; returns ``(pka, train_rmse)``.

    Parameters
    ----------
    counts : (N, 9) ionizable-group counts, ``gbms.scale.count_ionizable``
    y : (N,) measured pI
    starts : list of nine-vectors, defaults to :func:`default_starts`
    n_jobs : processes used to evaluate the starts in parallel
    """
    if starts is None:
        starts = default_starts()
    tasks = [(np.asarray(x0, float), counts, y, bounds) for x0 in starts]
    if n_jobs > 1:
        from multiprocessing import Pool

        with Pool(min(n_jobs, len(tasks))) as pool:
            results = pool.map(_fit_one_start, tasks)
    else:
        results = [_fit_one_start(task) for task in tasks]
    rmse, pka = min(results, key=lambda r: r[0])
    return pka, rmse
