# -*- coding: utf-8 -*-
"""
Physical pI engine: nine-pKa Henderson-Hasselbalch charge balance.

Faithful re-implementation of pKa_env_shift_analysis/common.compute_pI
(pKa order: N_TER, C_TER, D, E, H, K, C, Y, R), vectorized with numpy only.
"""
import numpy as np

# indices of positively (basic) titratable groups: N_TER, His, Lys, Arg
BASIC_IDX = np.array([0, 4, 5, 8])
# residue letter -> column in the 9-count vector
AA_TO_COL = {"D": 2, "E": 3, "H": 4, "K": 5, "C": 6, "Y": 7, "R": 8}


def residue_counts(sequence: str) -> np.ndarray:
    """9-vector [N_TER, C_TER, D, E, H, K, C, Y, R]; termini count once."""
    v = np.zeros(9, dtype=np.float64)
    v[0] = 1.0
    v[1] = 1.0
    for ch in sequence.upper():
        j = AA_TO_COL.get(ch)
        if j is not None:
            v[j] += 1.0
    return v


def compute_pi(pka, counts, ph_low=2.0, ph_high=12.0,
               tol=1e-8, max_iters=60) -> np.ndarray:
    """Vectorized bisection root of Q(pH) = N_basic - sum_j n_j sigma_j(pH)."""
    pka = np.asarray(pka, dtype=np.float64)
    counts = np.atleast_2d(np.asarray(counts, dtype=np.float64))
    n = counts.shape[0]
    n_basic = counts[:, BASIC_IDX].sum(axis=1)
    low = np.full(n, ph_low, dtype=np.float64)
    high = np.full(n, ph_high, dtype=np.float64)
    for _ in range(max_iters):
        mid = (low + high) * 0.5
        sigma = 1.0 / (1.0 + np.power(10.0, pka[None, :] - mid[:, None]))
        q = n_basic - (counts * sigma).sum(axis=1)
        go_low = q > 0.0
        low = np.where(go_low, mid, low)
        high = np.where(go_low, high, mid)
        if np.max(high - low) < tol:
            break
    return ((low + high) * 0.5).reshape(-1)
