# -*- coding: utf-8 -*-
"""Rebuild the server SVR asset from the ESMpI model in this repository.

ESMpI is defined on the GBMS pKa baseline fitted on the training partition
(``results/tables/pka_scale.csv``):

    pI = solve_pi(PKA_GBMS, counts) + SVR(pooled ESM2-150M embedding)

where the SVR is trained on residual = exp_pI - GBMS_baseline_pI over the
training partition and the seven pooling weights are the nested-CV winner
(``results/tables/pooling_weights.csv``).  This script refits that model from
the canonical package and writes ``assets/esmpi_svr.npz`` in the format
consumed by ``app/svr_numpy.py``.

Verification (all printed, the critical ones asserted):
  1. refit sklearn test predictions == results/tables/per_protein_test.csv pI_ESM_GBMS
  2. numpy SVR (app/svr_numpy) == sklearn SVR on test embeddings (max|d|)
  3. server end-to-end pI (ONNX embeddings + GBMS baseline) == pI_ESM_GBMS

Run (needs the training environment: numpy, pandas, scikit-learn):
    python tools/build_svr.py
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER_ROOT = os.path.dirname(HERE)
REPO_ROOT = os.path.dirname(SERVER_ROOT)
ASSET_DIR = os.path.join(SERVER_ROOT, "assets")

sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SERVER_ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from esmpi import model as M  # noqa: E402
from esmpi.dataset import DERIVED, EXTERNAL, TABLES, counts_of, load_master, load_split  # noqa: E402
from gbms import DIMS, solve_pi  # noqa: E402


def log(msg):
    print(msg, flush=True)


def main():
    # --- 1. canonical data -------------------------------------------------
    df = load_master()
    part = load_split("pidb").reindex(df.global_idx).to_numpy()
    y = df["exp_pI"].to_numpy(float)
    counts = counts_of(df)
    pt_raw = np.load(str(EXTERNAL / "esm2_pertype_150m.npz"), allow_pickle=True)
    pt = pt_raw["site_per_type"].astype(np.float64)
    cn = pt_raw["site_counts"].astype(np.float64)
    assert [str(k) for k in pt_raw["keys"]] == df["sequence"].tolist()
    tr = part == "train"
    te = part == "test"
    log(f"loaded: N={len(df)}  train={tr.sum()}  test={te.sum()}  pt={pt.shape}")

    # ESMpI baseline = GBMS scale fitted on the training partition
    pka_map = json.loads((DERIVED / "pka_gbms.json").read_text(encoding="utf-8"))["pka"]
    pka = np.array([pka_map[k] for k in DIMS], dtype=np.float64)
    base = solve_pi(pka, counts)
    log(f"baseline PKA_GBMS = {[round(v, 4) for v in pka.tolist()]}")

    # --- 2. winner weights + refit the SVR on GBMS residuals ---------------
    nc = pd.read_csv(DERIVED / "nested_cv" / "esm2150m__GBMS_pIDB.csv")
    w = np.array([float(nc[f"w_{aa}"].iloc[0]) for aa in "DEHKCYR"])
    wc = cn * w[None, :]
    X = np.einsum("nk,nkh->nh", wc, pt) / np.clip(
        wc.sum(1, keepdims=True), 1e-9, None)
    X = X.astype(np.float32)

    sw = M.sample_weight(y[tr])
    est = M.make_esm_svr()
    est.fit(X[tr], y[tr] - base[tr], svr__sample_weight=sw)
    sc = est.named_steps["standardscaler"]
    svr = est.named_steps["svr"]
    pred_test = base[te] + est.predict(X[te])

    # --- 3. verify against the paper's published per-protein file ----------
    paper = pd.read_csv(TABLES / "per_protein_test.csv")
    te_idx = df["global_idx"][te].to_numpy()
    p_ref = paper.set_index("global_idx").loc[te_idx, "pI_ESM_GBMS"].to_numpy(float)
    d_paper = np.abs(pred_test - p_ref)
    log(f"[verify] refit sklearn vs paper pI_ESM_GBMS: "
        f"max|d|={d_paper.max():.3e}  mean|d|={d_paper.mean():.3e}  "
        f"RMSE(ref)={np.sqrt(np.mean((p_ref - y[te])**2)):.4f}")
    assert d_paper.max() < 1e-6, "refit does not reproduce paper pI_ESM_GBMS"

    # --- 4. export numpy SVR asset -----------------------------------------
    os.makedirs(ASSET_DIR, exist_ok=True)
    npz_path = os.path.join(ASSET_DIR, "esmpi_svr.npz")
    np.savez(
        npz_path,
        scaler_mean=sc.mean_.astype(np.float64),
        scaler_scale=sc.scale_.astype(np.float64),
        support_vectors=svr.support_vectors_.astype(np.float64),
        dual_coef=svr.dual_coef_.ravel().astype(np.float64),
        intercept=svr.intercept_.astype(np.float64),
        gamma=np.float64(svr._gamma),
        C=np.float64(0.5), epsilon=np.float64(0.05),
    )
    log(f"[export] {npz_path}: {svr.support_vectors_.shape[0]} support vectors, "
        f"gamma={svr._gamma:.6g}")

    # --- 5. numpy SVR reproduces sklearn -----------------------------------
    from app.svr_numpy import NumpyRbfSVR  # noqa: E402
    mine = NumpyRbfSVR(npz_path)
    p_sk = est.predict(X[te])
    p_np = mine.predict(X[te])
    d_svr = np.abs(p_sk - p_np)
    log(f"[verify] numpy-SVR vs sklearn on test: max|d|={d_svr.max():.3e}  "
        f"mean|d|={d_svr.mean():.3e}")
    assert d_svr.max() < 1e-6, "numpy SVR disagrees with sklearn"

    # --- 6. end-to-end server (ONNX embeddings + GBMS baseline) ------------
    seqs_te = df["sequence"][te].tolist()
    from app.pipeline import PIESMPipeline  # noqa: E402
    for backend in ("fp32", "int8"):
        pipe = PIESMPipeline(backend=backend)
        out = pipe.predict(seqs_te)
        p_srv = np.array([o["pI"] for o in out], float)
        d_srv = np.abs(p_srv - p_ref)
        log(f"[verify] server {backend:4s} end-to-end vs paper pI_ESM_GBMS: "
            f"max|d|={d_srv.max():.3e}  mean|d|={d_srv.mean():.3e}  "
            f"RMSE={np.sqrt(np.mean((p_srv - y[te])**2)):.4f}")
        # fp32 should be essentially bit-identical to the paper; int8 may
        # differ by a small quantization amount.
        if backend == "fp32":
            assert d_srv.max() < 1e-3, (
                f"fp32 server end-to-end too far from paper: max|d|={d_srv.max()}")

    log("DONE. GBMS-baseline SVR asset rebuilt and verified.")


if __name__ == "__main__":
    main()
