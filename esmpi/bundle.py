# -*- coding: utf-8 -*-
"""Saved ESMpI models: fit once, predict anywhere.

A bundle is a dict with the fitted SVR pipeline, the seven pooling weights,
the pKa scale name and the validation protocol that produced it.  Applying it
needs only per-type embeddings; see :meth:`esmpi.predict.ESMpI.load` for the
usual path.
"""
from __future__ import annotations

import joblib
import numpy as np

from .baselines import baseline_pi
from .embeddings import pool


def load_model(path):
    """Read a joblib bundle written by ``scripts/export_models.py``."""
    return joblib.load(path)


def predict_pI(bundle, pt, cn, sequences):
    """pI for sequences described by per-type embeddings ``(pt, cn)``."""
    sequences = list(sequences)
    pt = np.asarray(pt, dtype=np.float64)
    cn = np.asarray(cn, dtype=np.float64)
    if pt.shape[0] != len(sequences) or cn.shape != (len(sequences), 7):
        raise ValueError("per-type embeddings are not aligned with the sequences")

    if bundle["pka_set"] == "ESM_raw":
        base = np.zeros(len(sequences))
    else:
        base = baseline_pi(bundle["pka_set"], sequences)
    pooled = pool(pt, cn, np.asarray(bundle["weights"], dtype=float))
    return base + np.asarray(bundle["pipeline"].predict(pooled))
