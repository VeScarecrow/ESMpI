# -*- coding: utf-8 -*-
"""
Full ESMpI inference pipeline (numpy + onnxruntime only).

sequence
   |-- physical branch : 9-pKa GBMS (fitted on the training partition)
                         Henderson-Hasselbalch pI (baseline)
   |-- ESM branch      : ONNX ESM-2 150M -> per-type mean over the 7
                         titratable residue types -> weighted 640-d pooling
                         (nested-CV weights) -> numpy RBF-SVR residual
   -> pI = baseline + residual

Sequences longer than 1022 residues use non-overlapping windows (each with
its own <cls>/<eos>); per-type embeddings are accumulated across windows
before averaging.  This reproduces the training protocol of
``esmpi/embeddings.py``, so training and deployment share one embedding
definition at every length.
"""
import os
import numpy as np
import onnxruntime as ort

from . import config as Cfg
from .physics import residue_counts, compute_pi
from .svr_numpy import NumpyRbfSVR
from .tokenizer_esm import EsmTokenizerLite


class PIESMPipeline:
    def __init__(self, backend: str = None, asset_dir: str = None):
        asset_dir = asset_dir or Cfg.ASSET_DIR
        backend = (backend or Cfg.BACKEND).lower()
        int8_path = os.path.join(asset_dir, "esm2_150m_int8.onnx")
        fp32_path = os.path.join(asset_dir, "esm2_150m_fp32.onnx")
        if backend == "fp32":
            onnx_path = fp32_path
            if not os.path.exists(onnx_path):  # graceful fallback
                onnx_path = int8_path
        else:
            onnx_path = int8_path
            if not os.path.exists(onnx_path):  # graceful fallback
                onnx_path = fp32_path
        self.backend = "int8" if onnx_path.endswith("int8.onnx") else "fp32"

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = Cfg.N_THREADS
        self.session = ort.InferenceSession(
            onnx_path, sess_options=so,
            providers=["CPUExecutionProvider"])

        self.tokenizer = EsmTokenizerLite(
            os.path.join(asset_dir, "esm2_vocab.json"))
        self.svr = NumpyRbfSVR(os.path.join(asset_dir, "esmpi_svr.npz"))
        self.pka = np.asarray(Cfg.PKA_GBMS, dtype=np.float64)
        self.w = np.asarray(Cfg.W_PAPER, dtype=np.float64)
        self.site_col = {s: i for i, s in enumerate(Cfg.SITE7)}

    # ------------------------------------------------------------------
    def _windows(self, sequences):
        """Build non-overlapping 1022-residue windows.

        Returns (window_id_lists, owners) where owners records
        (sequence_index, start, window_residue_length)."""
        windows, owners = [], []
        for i, s in enumerate(sequences):
            for st in range(0, len(s), Cfg.WINDOW_RES):
                chunk = s[st:st + Cfg.WINDOW_RES]
                windows.append(self.tokenizer.encode(chunk))
                owners.append((i, st, len(chunk)))
        return windows, owners

    def _embed_pool640(self, sequences):
        """Windowed ONNX forward -> (n,7,H) per-type sums/counts -> (n,640)."""
        n, H = len(sequences), self.svr.mean.shape[0]
        pt_sum = np.zeros((n, 7, H), dtype=np.float64)
        cn = np.zeros((n, 7), dtype=np.float64)

        windows, owners = self._windows(sequences)
        # group equally-long windows together to minimize padding waste;
        # results are accumulated per owner index, so batch order is free
        order = sorted(range(len(windows)), key=lambda i: len(windows[i]))
        for st in range(0, len(windows), Cfg.WINDOW_BATCH):
            idxs = order[st:st + Cfg.WINDOW_BATCH]
            batch = [windows[i] for i in idxs]
            own = [owners[i] for i in idxs]
            L = max(len(w) for w in batch)
            ids = np.full((len(batch), L), self.tokenizer.pad_id,
                          dtype=np.int64)
            mask = np.zeros((len(batch), L), dtype=np.int64)
            for j, w in enumerate(batch):
                ids[j, :len(w)] = w
                mask[j, :len(w)] = 1
            hidden = self.session.run(
                ["last_hidden_state"],
                {"input_ids": ids, "attention_mask": mask})[0]
            for j, (si, start, wlen) in enumerate(own):
                resid = hidden[j, 1:1 + wlen, :].astype(np.float64)
                chars = sequences[si][start:start + wlen]
                for pos, ch in enumerate(chars):
                    k = self.site_col.get(ch)
                    if k is not None:
                        pt_sum[si, k] += resid[pos]
                        cn[si, k] += 1.0

        # per-type mean (empty types stay zero), then C3 weighted pooling,
        # identical to z164_common.load_emb_pool
        pt = np.where(cn[:, :, None] > 0,
                      pt_sum / np.maximum(cn[:, :, None], 1.0), 0.0)
        wc = cn * self.w[None, :]
        v = np.einsum("nk,nkh->nh", wc, pt) / np.clip(
            wc.sum(axis=1, keepdims=True), 1e-9, None)
        return v.astype(np.float32)

    # ------------------------------------------------------------------
    def predict(self, sequences: list[str]):
        """Returns list of dicts: baseline_pI, residual, pI, counts, warnings."""
        seq_clean = [s.strip().upper() for s in sequences]
        v = self._embed_pool640(seq_clean)
        residual = self.svr.predict(v)

        counts = np.stack([residue_counts(s) for s in seq_clean])
        baseline = compute_pi(self.pka, counts,
                              Cfg.PH_LOW, Cfg.PH_HIGH, Cfg.PH_TOL,
                              Cfg.PH_MAX_ITERS)
        pI = baseline + residual

        out = []
        for i, s in enumerate(seq_clean):
            warns = []
            if len(s) > Cfg.WINDOW_RES:
                warns.append(
                    f"long sequence ({len(s)} residues): processed as "
                    f"non-overlapping {Cfg.WINDOW_RES}-residue windows")
            nonstd = sorted({ch for ch in s if ch not in Cfg.STANDARD_AA})
            if nonstd:
                warns.append(
                    f"non-standard amino-acid symbol(s) {''.join(nonstd)} "
                    "ignored by the physical charge counter")
            out.append(dict(
                sequence_length=len(s),
                baseline_pI=float(baseline[i]),
                residual=float(residual[i]),
                pI=float(pI[i]),
                counts=counts[i].astype(int).tolist(),
                warnings=warns))
        return out


# lazy process-wide singleton (model load takes seconds)
_PIPELINE: PIESMPipeline | None = None


def get_pipeline() -> PIESMPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = PIESMPipeline()
    return _PIPELINE
