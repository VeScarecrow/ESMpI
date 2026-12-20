# -*- coding: utf-8 -*-
"""Henderson-Hasselbalch charge model and the published pKa scales.

The isoelectric point of a protein is the pH at which its net charge is zero.
That charge depends on how many ionizable groups the sequence carries and on
the pKa assigned to each group type.  Every scale in this package uses the
same nine-component layout::

    [N-terminus, C-terminus, Asp, Glu, His, Lys, Cys, Tyr, Arg]

Two root finders are provided on purpose:

* ``solve_pi`` (also exposed as ``solve_pi_model``) is a symmetric bisection on
  [2, 12] with a tight tolerance and an analytic gradient; it is the model
  baseline, used by the GBMS fit, the ESMpI predictions and the saved bundles.
* ``solve_pi_reference`` reproduces the asymmetric bisection of the IPC2
  reference implementation (start 6.51, tolerance 0.01) so that the nineteen
  literature pI values match the input of the official IPC2.svr.19 model.

The two agree to about 0.007 pI, which is enough to move a reported RMSE in
the fourth decimal.  Every model-side pI therefore goes through
``solve_pi_model``, and only the nineteen literature scales use the reference
bisection.
"""
from __future__ import annotations

import re

import numpy as np

DIMS = ["N_TER", "C_TER", "asp", "glu", "his", "lys", "cys", "tyr", "arg"]
BASIC_IDX = [0, 4, 5, 8]    # groups that gain a proton (positive when charged)
ACID_IDX = [1, 2, 3, 6, 7]  # groups that lose a proton (negative when charged)

# 18 published scales. Columns: [N_TER, C_TER, ASP, GLU, HIS, LYS, CYS, TYR, ARG]
SCALES = {
    "Bjellqvist":   [7.50, 3.55, 4.05, 4.45, 5.98, 10.00, 9.00, 10.00, 12.00],
    "DTASelect":    [8.00, 3.10, 4.40, 4.40, 6.50, 10.00, 8.50, 10.00, 12.00],
    "Dawson":       [8.20, 3.20, 3.90, 4.30, 6.00, 10.50, 8.30, 10.10, 12.00],
    "EMBOSS":       [8.60, 3.60, 3.90, 4.10, 6.50, 10.80, 8.50, 10.10, 12.50],
    "Grimsley":     [7.70, 3.30, 3.50, 4.20, 6.60, 10.50, 6.80, 10.30, 12.04],
    "IPC2_peptide": [7.947, 2.977, 3.969, 4.504, 6.439, 8.165, 9.454, 9.153, 11.493],
    "IPC2_protein": [5.779, 6.065, 3.766, 4.497, 5.492, 9.247, 7.890, 11.491, 10.223],
    "IPC_peptide":  [9.564, 2.383, 3.887, 4.317, 6.018, 10.517, 8.297, 10.071, 12.503],
    "IPC_protein":  [9.094, 2.869, 3.872, 4.412, 5.637, 9.052, 7.555, 10.850, 11.840],
    "Lehninger":    [9.69, 2.34, 3.86, 4.25, 6.00, 10.50, 8.33, 10.00, 12.40],
    "Nozaki":       [7.50, 3.80, 4.00, 4.40, 6.30, 10.40, 9.50, 9.60, 12.00],
    "Patrickios":   [11.20, 4.20, 4.20, 4.20, 0.00, 11.20, 0.00, 0.00, 11.20],
    "Rodwell":      [8.00, 3.10, 3.68, 4.25, 6.00, 11.50, 8.33, 10.07, 11.50],
    "Sillero":      [8.20, 3.20, 4.00, 4.50, 6.40, 10.40, 9.00, 10.00, 12.00],
    "Solomon":      [9.60, 2.40, 3.90, 4.30, 6.00, 10.50, 8.30, 10.10, 12.50],
    "Thurlkill":    [8.00, 3.67, 3.67, 4.25, 6.54, 10.40, 8.55, 9.84, 12.00],
    "Toseland":     [8.71, 3.19, 3.60, 4.29, 6.33, 10.45, 6.87, 9.61, 12.00],
    "Wikipedia":    [8.20, 3.65, 3.90, 4.07, 6.04, 10.54, 8.18, 10.46, 12.48],
}
SCALES = {k: np.asarray(v, dtype=np.float64) for k, v in SCALES.items()}
SCALE_ORDER = sorted(SCALES)          # dictionary order, as in the reference code
PKA_IPC1 = SCALES["IPC_protein"]      # Kozlowski 2016 scale: the classic baseline
PKA_IPC2 = SCALES["IPC2_protein"]     # IPC2 2021 scale: F19 feature, not our baseline

# Bjellqvist residue-specific terminal corrections (as in the reference ipc.py)
PK_NTER = {"A": 7.59, "M": 7.00, "S": 6.93, "P": 8.36, "T": 6.82, "V": 7.44, "E": 7.70}
PK_CTER = {"D": 4.55, "E": 4.75}

# ProMoST residue-specific pKa (as in the reference ipc.py)
PROMOST_MID = {"D": 4.07, "E": 4.45, "C": 8.28, "Y": 9.84,
               "H": 6.08, "K": 9.80, "R": 12.50}
# [C-terminal value, mid value, N-terminal value]
PROMOST_END = {
    "K": [10.00, 9.80, 10.30], "R": [11.50, 12.50, 11.50], "H": [4.89, 6.08, 6.89],
    "D": [3.57, 4.07, 4.57], "E": [4.15, 4.45, 4.75], "C": [8.00, 8.28, 9.00],
    "Y": [9.34, 9.84, 10.34], "U": [5.20, 5.43, 5.60],
}
PROMOST_MID_END = {  # [C-terminal, N-terminal] when the terminal residue is not in PROMOST_END
    "G": [7.50, 3.70], "A": [7.58, 3.75], "S": [6.86, 3.61], "P": [8.36, 3.40],
    "V": [7.44, 3.69], "T": [7.02, 3.57], "C": [8.12, 3.10], "I": [7.48, 3.72],
    "L": [7.46, 3.73], "J": [7.46, 3.73], "N": [7.22, 3.64], "D": [7.70, 3.50],
    "Q": [6.73, 3.57], "K": [6.67, 3.40], "E": [7.19, 3.50], "M": [6.98, 3.68],
    "H": [7.18, 3.17], "F": [6.96, 3.98], "R": [6.76, 3.41], "Y": [6.83, 3.60],
    "W": [7.11, 3.78], "X": [7.26, 3.57], "Z": [6.96, 3.535], "B": [7.46, 3.57],
    "U": [5.20, 5.60], "O": [7.00, 3.50],
}

AA20 = list("ACDEFGHIKLMNPQRSTVWY")
TITR = list("DEHKCYR")
_COUNT_MAP = {"D": 2, "E": 3, "H": 4, "K": 5, "C": 6, "Y": 7, "R": 8}


def normalize_sequence(s: str) -> str:
    """Upper-case a sequence and map non-standard residues Z->Q, U->C, B->N."""
    s = str(s).strip().upper()
    return s.translate(str.maketrans({"Z": "Q", "U": "C", "B": "N"}))


def scale_slug(name: str) -> str:
    """File-name-safe form of a scale name, e.g. ``GBMS (pIDB)`` -> ``GBMS_pIDB``."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def count_ionizable(seqs) -> np.ndarray:
    """(N, 9) counts of ionizable groups in ``DIMS`` order (one N and one C term)."""
    c = np.zeros((len(seqs), 9), dtype=np.float64)
    for i, s in enumerate(seqs):
        c[i, 0] = c[i, 1] = 1.0
        for ch in s:
            j = _COUNT_MAP.get(ch)
            if j is not None:
                c[i, j] += 1.0
    return c


def solve_pi(pka, counts, lo=2.0, hi=12.0, tol=1e-8, max_iter=60):
    """Zero-net-charge pH by bisection; ``pka`` is (9,) or (N, 9)."""
    pka = np.asarray(pka, dtype=np.float64)
    if pka.ndim == 1:
        pka = np.tile(pka, (counts.shape[0], 1))
    n_basic = counts[:, BASIC_IDX].sum(axis=1)
    low = np.full(counts.shape[0], lo, dtype=np.float64)
    high = np.full(counts.shape[0], hi, dtype=np.float64)
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        s = 1.0 / (1.0 + np.power(10.0, pka - mid[:, None]))
        q = n_basic - (counts * s).sum(axis=1)
        up = q > 0.0
        low = np.where(up, mid, low)
        high = np.where(up, high, mid)
        if np.max(high - low) < tol:
            break
    return 0.5 * (low + high)


def solve_pi_with_gradient(pka, counts, tol=1e-7, max_iter=60):
    """``solve_pi`` plus d pI / d pKa, from the implicit function theorem.

    The gradient row sums to one: each group type shifts the pI by its share of
    the titration capacity at the solution pH.
    """
    pka = np.asarray(pka, dtype=np.float64)
    if pka.ndim == 1:
        pka = np.tile(pka, (counts.shape[0], 1))
    n = counts.shape[0]
    n_basic = counts[:, BASIC_IDX].sum(axis=1)
    low = np.full(n, 2.0)
    high = np.full(n, 12.0)
    s = None
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        s = 1.0 / (1.0 + np.power(10.0, pka - mid[:, None]))
        q = n_basic - (counts * s).sum(axis=1)
        up = q > 0.0
        low = np.where(up, mid, low)
        high = np.where(up, high, mid)
        if np.max(high - low) < tol:
            break
    pi = 0.5 * (low + high)
    w = counts * s * (1.0 - s)
    norm = w.sum(axis=1)
    return pi, w / np.where(norm > 0, norm, 1.0)[:, None]


def solve_pi_reference(pka, counts):
    """Asymmetric bisection of the IPC2 reference implementation.

    Start pH 6.51, bracket [0, 14], stop when both bracket sides shrink below
    0.01.  Used only to build the nineteen literature pI values, so that they
    match the official svr.19 input bit for bit.
    """
    pka = np.asarray(pka, dtype=np.float64)
    if pka.ndim == 1:
        pka = np.tile(pka, (counts.shape[0], 1))
    n_basic = counts[:, BASIC_IDX].sum(axis=1)
    pH = np.full(counts.shape[0], 6.51)
    pHprev = np.zeros(counts.shape[0])
    pHnext = np.full(counts.shape[0], 14.0)
    while True:
        s_acid = 1.0 / (1.0 + np.power(10.0, pka - pH[:, None]))
        neg = (counts[:, ACID_IDX] *
               np.take_along_axis(s_acid, np.array([ACID_IDX]), axis=1)).sum(axis=1)
        pos = (counts[:, 0] * 1.0 / (1.0 + np.power(10.0, pH - pka[:, 0]))
               + counts[:, 4] * 1.0 / (1.0 + np.power(10.0, pH - pka[:, 4]))
               + counts[:, 5] * 1.0 / (1.0 + np.power(10.0, pH - pka[:, 5]))
               + counts[:, 8] * 1.0 / (1.0 + np.power(10.0, pH - pka[:, 8])))
        q = pos - neg
        go_low = q < 0.0
        old = pH.copy()
        pH = np.where(go_low, pH - (pH - pHprev) / 2.0, pH + (pHnext - pH) / 2.0)
        pHnext = np.where(go_low, old, pHnext)
        pHprev = np.where(go_low, pHprev, old)
        if np.all((pH - pHprev < 0.01) & (pHnext - pH < 0.01)):
            return pH


def solve_pi_model(pka, counts):
    """pI of the model baseline: the tight bisection of :func:`solve_pi`.

    This is the one named entry point for every model-side pI -- the GBMS rows
    of :func:`esmpi.baselines.physical_baselines`, the ESMpI fit and prediction
    in :mod:`esmpi.predict`, and :func:`esmpi.bundle.predict_pI` -- so the same
    protein and pKa scale give exactly one pI in the whole repository.
    """
    return solve_pi(pka, counts)


def promost_pi(seqs, counts):
    """ProMoST pI: residue-specific termini with the reference bisection."""
    n = len(seqs)
    ntr = np.zeros(n)
    ctr = np.zeros(n)
    for i, s in enumerate(seqs):
        a, z = s[0], s[-1]
        ntr[i] = PROMOST_END[a][2] if a in PROMOST_END else PROMOST_MID_END[a][1]
        ctr[i] = PROMOST_END[z][0] if z in PROMOST_END else PROMOST_MID_END[z][0]
    mid = np.array([PROMOST_MID[ch] for ch in ["D", "E", "C", "Y", "H", "K", "R"]])
    cm = counts[:, [2, 3, 6, 7, 4, 5, 8]]
    pH = np.full(n, 6.51)
    pHprev = np.zeros(n)
    pHnext = np.full(n, 14.0)
    while True:
        q = (-1.0 / (1.0 + np.power(10.0, ntr - pH))          # N-terminus (acid form)
             + 1.0 / (1.0 + np.power(10.0, pH - ctr))         # C-terminus (base form)
             - np.sum(cm[:, :4] / (1.0 + np.power(10.0, mid[:4] - pH[:, None])), axis=1)
             + np.sum(cm[:, 4:] / (1.0 + np.power(10.0, pH[:, None] - mid[4:])), axis=1))
        go_low = q < 0.0
        old = pH.copy()
        pH = np.where(go_low, pH - (pH - pHprev) / 2.0, pH + (pHnext - pH) / 2.0)
        pHnext = np.where(go_low, old, pHnext)
        pHprev = np.where(go_low, pHprev, old)
        if np.all((pH - pHprev < 0.01) & (pHnext - pH < 0.01)):
            return pH
