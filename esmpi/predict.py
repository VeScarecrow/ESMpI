# -*- coding: utf-8 -*-
"""ESMpI: pI from sequence, physical baseline plus a learned correction.

    pI = pI_HH(pKa_GBMS, ionizable counts) + SVR(pooled ESM-2 150M embeddings)

The physical part costs nothing and is exactly reproducible.  The SVR only
learns the residual, so it is trained on ``pI_measured - pI_HH`` with the seven
pooling weights fixed to the nested-CV winner.  Proteins from the bundled
2,324-protein dataset reuse the frozen embeddings and give exact offline
predictions; other sequences need ``torch`` + ``transformers`` to be embedded.

Typical use::

    from esmpi import ESMpI

    model = ESMpI.load()
    model.predict(["KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQ"])
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gbms.scale import (PKA_IPC1, count_ionizable, normalize_sequence,
                        solve_pi_model)

from . import model as M
from .dataset import DERIVED, load_master, load_pi_scale, load_split
from .embeddings import DEFAULT_ENCODER, ION, load_pertype, pool

WINDOW_RESIDUES = 1022          # ESM-2 positional limit minus special tokens
WINNER_WEIGHTS = DERIVED / "nested_cv" / "esm2150m__GBMS_pIDB.csv"

_TORCH = None
_TORCH_CACHE = {}


def winner_weights(path=WINNER_WEIGHTS) -> np.ndarray:
    """Pooling weights of the reported model, in ``D/E/H/K/C/Y/R`` order."""
    frame = pd.read_csv(path)
    return np.array([float(frame[f"w_{aa}"].iloc[0]) for aa in ION])


class ESMpI:
    """A fitted ESMpI model: an SVR on the residual of a nine-pKa baseline."""

    def __init__(self, estimator, weights, pka):
        self.estimator = estimator
        self.weights = np.asarray(weights, dtype=float)
        self.pka = np.asarray(pka, dtype=float)
        self._pooled = None
        self._row_of = None

    # -- construction ------------------------------------------------------
    @classmethod
    def load(cls, encoder=DEFAULT_ENCODER, weights=None):
        """Refit the reported model on the bundled dataset (no torch needed).

        The fit is deterministic: frozen embeddings, fixed weights, one SVR on
        the training partition.  It reproduces the published scores exactly.
        """
        frame = load_master()
        train = load_split("pidb").reindex(frame["global_idx"]).to_numpy() == "train"
        pt, cn = load_pertype(encoder, frame["sequence"].tolist())
        weights = winner_weights() if weights is None else np.asarray(weights, float)
        pka = load_pi_scale("pidb")

        pooled = pool(pt, cn, weights)
        measured = frame["exp_pI"].to_numpy(float)
        baseline = solve_pi_model(pka, count_ionizable(frame["sequence"].tolist()))
        estimator = M.make_esm_svr()
        estimator.fit(pooled[train], (measured - baseline)[train],
                      svr__sample_weight=M.sample_weight(measured[train]))

        model = cls(estimator, weights, pka)
        model._pooled = pooled
        model._row_of = {seq: i for i, seq in enumerate(frame["sequence"])}
        return model

    # -- prediction --------------------------------------------------------
    def physical(self, sequences, scale="gbms") -> np.ndarray:
        """Charge-balance pI with the fitted GBMS scale or the classic IPC one."""
        pka = self.pka if scale == "gbms" else PKA_IPC1
        counts = count_ionizable([normalize_sequence(s) for s in sequences])
        return solve_pi_model(pka, counts)

    def predict(self, sequences) -> np.ndarray:
        """pI per sequence; NaN for novel sequences without ``torch``."""
        seqs = [normalize_sequence(s) for s in sequences]
        known = np.zeros(len(seqs), bool)
        if self._row_of is not None:
            known = np.array([s in self._row_of for s in seqs])

        predicted = self.physical(seqs)
        rows = [self._row_of[s] for s in np.asarray(seqs, dtype=object)[known]]
        if rows:
            predicted[known] += self.estimator.predict(self._pooled[rows])
        novel = [s for s, k in zip(seqs, known) if not k]
        if novel:
            if not has_torch():
                return np.where(known, predicted, np.nan)
            predicted[~known] += self.estimator.predict(embed_sequences(novel))
        return predicted

    def predict_frame(self, sequences) -> pd.DataFrame:
        """Predictions with both baselines and the embedding source."""
        seqs = [normalize_sequence(s) for s in sequences]
        bundled = (np.array([s in self._row_of for s in seqs])
                   if self._row_of is not None else np.zeros(len(seqs), bool))
        return pd.DataFrame({
            "sequence": seqs,
            "length": [len(s) for s in seqs],
            "IPC_pI": self.physical(seqs, scale="ipc"),
            "GBMS_pI": self.physical(seqs),
            "ESMpI_pI": self.predict(seqs),
            "embedded_from": np.where(bundled, "bundled",
                                      np.where(has_torch(), "on the fly", "unavailable")),
        })

    def residual(self, sequences) -> np.ndarray:
        """The learned correction on top of the physical baseline."""
        return self.predict(sequences) - self.physical(sequences)

    def test_metrics(self) -> dict:
        """RMSE, MAE, R^2 and outlier rate on the held-out partition."""
        frame = load_master()
        test = np.flatnonzero(
            load_split("pidb").reindex(frame["global_idx"]).to_numpy() == "test")
        pt, cn = load_pertype(DEFAULT_ENCODER, frame["sequence"].tolist())
        pooled = pool(pt, cn, self.weights)[test]
        predicted = self.physical(frame["sequence"].iloc[test]) + \
            self.estimator.predict(pooled)
        return M.metrics(frame["exp_pI"].to_numpy(float)[test], predicted)


def has_torch() -> bool:
    """Whether novel sequences can be embedded in this environment."""
    global _TORCH
    if _TORCH is None:
        try:
            import torch  # noqa: F401
            from transformers import AutoTokenizer, EsmModel  # noqa: F401
            _TORCH = True
        except Exception:
            _TORCH = False
    return _TORCH


def embed_sequences(sequences) -> np.ndarray:
    """Pooled ESM-2 150M features for novel sequences (torch required)."""
    import torch
    from transformers import AutoTokenizer, EsmModel

    if "tok" not in _TORCH_CACHE:
        name = "facebook/esm2_t30_150M_UR50D"
        _TORCH_CACHE["tok"] = AutoTokenizer.from_pretrained(name)
        _TORCH_CACHE["mdl"] = EsmModel.from_pretrained(name).eval()
    tok, mdl = _TORCH_CACHE["tok"], _TORCH_CACHE["mdl"]
    weights = winner_weights()
    site = {aa: i for i, aa in enumerate(ION)}

    pt = np.zeros((len(sequences), len(ION), mdl.config.hidden_size))
    cn = np.zeros((len(sequences), len(ION)))
    with torch.no_grad():
        for row, seq in enumerate(sequences):
            for start in range(0, len(seq), WINDOW_RESIDUES):
                chunk = seq[start:start + WINDOW_RESIDUES]
                enc = tok(chunk, return_tensors="pt", add_special_tokens=True)
                states = mdl(**enc).last_hidden_state[0].numpy().astype(float)
                residues = states[1:1 + len(chunk)]
                for pos, aa in enumerate(chunk):
                    k = site.get(aa)
                    if k is not None:
                        pt[row, k] += residues[pos]
                        cn[row, k] += 1.0
    pt = np.where(cn[:, :, None] > 0, pt / np.maximum(cn[:, :, None], 1.0), 0.0)
    return pool(pt, cn, weights).astype(np.float32)
