# -*- coding: utf-8 -*-
"""
Global constants and asset locations for the ESMpI server.

Everything here is plain Python so the runtime needs neither torch nor
scikit-learn: the physical constants are frozen values from the canonical
pipeline (``scripts/fit_pka_scale.py`` -> ``data/derived/pka_gbms.json``).
"""
import os

# --- paths ---
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSET_DIR = os.environ.get("ESMPI_ASSETS", os.path.join(ROOT, "assets"))
ONNX_INT8 = os.path.join(ASSET_DIR, "esm2_150m_int8.onnx")
ONNX_FP32 = os.path.join(ASSET_DIR, "esm2_150m_fp32.onnx")
SVR_ASSETS = os.path.join(ASSET_DIR, "esmpi_svr.npz")
VOCAB_JSON = os.path.join(ASSET_DIR, "esm2_vocab.json")

# "fp32" = full-precision reference (default, matches the paper pipeline);
# "int8" = fast quantized model (smaller/faster, but quantization drift is
# amplified by the ESM embeddings). See server/README.md section 6.
BACKEND = os.environ.get("ESMPI_BACKEND", "fp32").lower()
# ORT intra-op threads. Default 4: on typical multi-core CPUs transformer
# inference stops scaling past ~4 threads per request (small-op scheduling
# overhead), leaving other cores free for concurrent requests. Override with
# ESMPI_THREADS (0 = let onnxruntime decide).
N_THREADS = int(os.environ.get(
    "ESMPI_THREADS", str(min(4, os.cpu_count() or 4))))

# --- sequence limits -----------------------------------------------------
# ESM-2 learned positional embeddings cover 1024 tokens per forward pass;
# 2 are <cls>/<eos>, so one window holds 1022 residues. Longer sequences are
# handled by non-overlapping windowed inference (identical to the training
# protocol of esmpi/embeddings.py), not truncated.
WINDOW_RES = 1022
MAX_RESIDUES = 10000     # hard API ceiling (max dataset protein is 2586)
MIN_RESIDUES = 1
# windows batched together in one ONNX call (memory/speed trade-off)
WINDOW_BATCH = int(os.environ.get("ESMPI_WINBATCH", "8"))

# ESMpI physical baseline: the nine pKa values fitted on the training
# partition by the GBMS protocol (13 starts, bounds [0, 14]).
# Order: N_TER, C_TER, asp(D), glu(E), his(H), lys(K), cys(C), tyr(Y), arg(R).
PKA_GBMS = [5.736150356956923, 5.7360773366879645, 3.8604206127826988,
            4.494233138062416, 5.499650105596882, 9.252481992470424,
            7.868087772165048, 12.842897077266736, 10.515213241105357]
# IPC2 protein pKa set, kept for reference / SI comparisons only (not the
# ESMpI baseline).
PKA_IPC2 = [5.779, 6.065, 3.766, 4.497, 5.492, 9.247, 7.890, 11.491, 10.223]

# seven titratable types pooled from ESM embeddings (pooling weight order)
SITE7 = ["D", "E", "H", "K", "C", "Y", "R"]
# pooling weights selected by nested cross-validation on the training partition
W_PAPER = [0.015625, 1.0, 1.0, 0.5, 1.0, 0.015625, 4.0]

# physical pI bisection engine
PH_LOW, PH_HIGH, PH_TOL, PH_MAX_ITERS = 2.0, 12.0, 1e-8, 60

# residue characters accepted beyond the 20 standard amino acids are taken
# from the exported ESM-2 vocabulary at runtime (B/U/X/Z/O etc. are present
# there); the 9-group charge counter ignores anything outside DEHKCYR,
# exactly as in the training pipeline.
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
