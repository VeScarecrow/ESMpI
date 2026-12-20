# -*- coding: utf-8 -*-
"""Physical pI baselines: the reference point ESMpI has to beat.

Nineteen scales are evaluated side by side: the two IPC scales, the two GBMS
fits in this repository (on the official training partition and on the
homology-controlled one), ProMoST and fourteen textbook scales.

The two GBMS rows are the model baselines, so they are evaluated with
:func:`gbms.solve_pi_model` -- the same tight bisection that ESMpI uses to
build its residual and that ``esmpi.bundle.predict_pI`` applies, which keeps
the physics-only score identical in ``esmpi_metrics.csv`` and
``scale_gain.csv``.  The other seventeen rows keep the reference bisection of
the IPC2 implementation, so those values stay bit-level aligned with the
official svr.19 input.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gbms.scale import (PK_CTER, PK_NTER, SCALES, count_ionizable,
                        promost_pi, solve_pi_model, solve_pi_reference)

from .dataset import load_pi_scale

PKA_ORDER = [
    "IPC", "IPC2", "GBMS (IPC75)", "GBMS (pIDB)", "ProMoST", "Toseland",
    "Dawson", "Wikipedia", "Rodwell", "Bjellqvist", "Lehninger", "Solomon",
    "Grimsley", "Nozaki", "Thurlkill", "EMBOSS", "DTASelect", "Sillero",
    "Patrickios",
]
_ALIASES = {"IPC": "IPC_protein", "IPC2": "IPC2_protein"}
# The two rows fitted here are the model baseline, not a literature scale.
MODEL_SCALES = ("GBMS (pIDB)", "GBMS (IPC75)")
# Bjellqvist side-chain values for D, E, H, K, C, Y, R: the starting guess of
# the pooling-weight search.
BJELLQVIST_SIDE_CHAIN = np.array([3.55, 4.45, 5.98, 10.00, 9.00, 10.00, 12.00])
_FITTED = {"GBMS (pIDB)": "pidb", "GBMS (IPC75)": "ipc"}


def _pka_of(name: str) -> np.ndarray:
    """Nine pKa values of one row: a fitted GBMS scale or a published table."""
    if name in _FITTED:
        return load_pi_scale(_FITTED[name])
    return SCALES[_ALIASES.get(name, name)]


def _baseline(name: str, seqs: list, counts: np.ndarray) -> np.ndarray:
    if name == "ProMoST":
        return promost_pi(seqs, counts)
    matrix = np.tile(_pka_of(name), (len(seqs), 1))
    if name == "Bjellqvist":
        for i, seq in enumerate(seqs):
            matrix[i, 0] = PK_NTER.get(seq[0], 7.5)
            matrix[i, 1] = PK_CTER.get(seq[-1], 3.55)
    solver = solve_pi_model if name in MODEL_SCALES else solve_pi_reference
    return solver(matrix, counts)


def baseline_pi(name: str, seqs) -> np.ndarray:
    """pI of a single row of :func:`physical_baselines`."""
    seqs = list(seqs)
    return _baseline(name, seqs, count_ionizable(seqs))


def physical_baselines(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """pI of every scale in ``PKA_ORDER`` for the rows of ``frame``."""
    seqs = frame["sequence"].tolist()
    counts = count_ionizable(seqs)
    return {name: _baseline(name, seqs, counts) for name in PKA_ORDER}
