# -*- coding: utf-8 -*-
"""Feature tables: nineteen literature pI values (F19), the GBMS pI, and 129
descriptors (149 columns in total).

``F19`` reproduces the IPC2 reference implementation exactly (same asymmetric
bisection, same Bjellqvist/ProMoST terminal rules), so the official
IPC2.protein.svr.19 model can be applied to these columns unchanged.

The extended table adds dispersion between the literature values, amino-acid
composition, terminal windows, a net-charge grid and buffer capacity at the
IPC2 pI.  It is what the IPC2.protein.svr.19 baseline is trained on; ESMpI
itself uses the ESM-2 embeddings instead (see :mod:`esmpi.embeddings`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gbms.scale import (AA20, ACID_IDX, BASIC_IDX, PK_CTER, PK_NTER,
                        PKA_IPC2, SCALE_ORDER, SCALES, TITR, count_ionizable,
                        promost_pi, solve_pi, solve_pi_reference)


def f19_features(seqs, counts) -> np.ndarray:
    """(N, 19) literature pI values: 18 global scales + ProMoST."""
    n = len(seqs)
    F = np.zeros((n, 19))
    for k, name in enumerate(SCALE_ORDER):
        pka = np.tile(SCALES[name], (n, 1))
        if name == "Bjellqvist":
            for i, s in enumerate(seqs):
                pka[i, 0] = PK_NTER.get(s[0], 7.5)
                pka[i, 1] = PK_CTER.get(s[-1], 3.55)
        F[:, k] = solve_pi_reference(pka, counts)
    F[:, 18] = promost_pi(seqs, counts)
    return np.round(F, 5)


def extended_features(seqs, counts, F19, pka_our) -> pd.DataFrame:
    """The 129 descriptors that follow the 20 pI columns."""
    n = len(seqs)
    feats = {}
    feats["pI_our"] = solve_pi(pka_our, counts)

    # dispersion of the 19 literature estimates
    feats["f19_std"] = F19.std(axis=1)
    feats["f19_min"] = F19.min(axis=1)
    feats["f19_max"] = F19.max(axis=1)
    feats["f19_range"] = feats["f19_max"] - feats["f19_min"]
    feats["f19_mean"] = F19.mean(axis=1)
    feats["f19_median"] = np.median(F19, axis=1)

    # composition
    L = np.array([len(s) for s in seqs], dtype=float)
    for aa in AA20:
        feats[f"frac_{aa}"] = np.array([s.count(aa) for s in seqs]) / L
    feats["frac_X"] = np.array([s.count("X") for s in seqs]) / L
    feats["log10_len"] = np.log10(L)
    for j, aa in enumerate(TITR):
        feats[f"dens_{aa}"] = counts[:, [2, 3, 4, 5, 6, 7, 8][j]] / L

    # terminal composition and 3-residue windows
    first = np.array([s[0] for s in seqs])
    last = np.array([s[-1] for s in seqs])
    vocab = AA20 + ["X"]
    for aa in vocab:
        feats[f"N1_{aa}"] = (first == aa).astype(float)
        feats[f"C1_{aa}"] = (last == aa).astype(float)
    win_n = np.zeros((n, 21))
    win_c = np.zeros((n, 21))
    for i, s in enumerate(seqs):
        head = s[:3].ljust(3, "X")
        tail = s[-3:].rjust(3, "X")
        for ch in head:
            if ch in vocab:
                win_n[i, vocab.index(ch)] += 1
        for ch in tail:
            if ch in vocab:
                win_c[i, vocab.index(ch)] += 1
    win_n /= 3.0
    win_c /= 3.0
    for j, aa in enumerate(vocab):
        feats[f"Nwin3_{aa}"] = win_n[:, j]
        feats[f"Cwin3_{aa}"] = win_c[:, j]

    # net charge on a pH grid and buffer capacity at the IPC2 pI
    pH_grid = np.arange(3, 12, dtype=float)
    Q = ((counts[:, None, BASIC_IDX] /
          (1.0 + np.power(10.0, pH_grid[None, :, None] - PKA_IPC2[BASIC_IDX][None, None, :]))
          ).sum(axis=2)
         - (counts[:, None, ACID_IDX] /
            (1.0 + np.power(10.0, PKA_IPC2[ACID_IDX][None, None, :] - pH_grid[None, :, None]))
            ).sum(axis=2))
    for j, ph in enumerate(pH_grid):
        feats[f"Q_pH{int(ph)}"] = Q[:, j] / L
    pI_ipc2 = F19[:, SCALE_ORDER.index("IPC2_protein")]
    sig = 1.0 / (1.0 + np.power(10.0, PKA_IPC2[None, :] - pI_ipc2[:, None]))
    feats["beta_at_pI"] = (counts * sig * (1 - sig)).sum(axis=1) / L
    return pd.DataFrame(feats)


def build_feature_table(seqs, pka_our):
    """Return ``(DataFrame, F19)``: the 149-column table and the 19 pI values."""
    counts = count_ionizable(seqs)
    F19 = f19_features(seqs, counts)
    ext = extended_features(seqs, counts, F19, pka_our)
    cols = {f"pI_{name}": F19[:, k] for k, name in enumerate(SCALE_ORDER)}
    cols["pI_ProMoST"] = F19[:, 18]
    base = pd.DataFrame(cols)
    return pd.concat([base.reset_index(drop=True), ext.reset_index(drop=True)], axis=1), F19
