# -*- coding: utf-8 -*-
"""
Verify the server against the predictions of the training pipeline.

The server hard-codes the GBMS pKa baseline fitted on the training partition
(``results/tables/pka_scale.csv``).  Reference numbers come from
``results/tables/per_protein_test.csv`` (396 held-out proteins, RMSE 0.8160).

Smoke (fast):
    python tools/verify_server.py --smoke
        - pooled-640 embedding parity on short + longest proteins
        - end-to-end pI on a handful of sequences

Full (minutes on CPU, runs all 396 pIDB-test proteins):
    python tools/verify_server.py --full
        - RMSE/MAE/bias of fp32 ONNX and int8 ONNX server vs the paper's
          published pI_ESM_GBMS (paper number: test RMSE 0.8160)
        - latency: single short/long protein and batch throughput
"""
import os
import sys
import time
import argparse
import warnings

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER_ROOT = os.path.dirname(HERE)
REPO_ROOT = os.path.dirname(SERVER_ROOT)
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SERVER_ROOT)

from esmpi.dataset import DERIVED, EXTERNAL, TABLES, load_master, load_split  # noqa: E402
from app.pipeline import PIESMPipeline  # noqa: E402


def metrics(y, p):
    e = p - y
    return (float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e))),
            float(np.mean(e)))


def _load():
    df = load_master()
    part = load_split("pidb").reindex(df.global_idx).to_numpy()
    pt_raw = np.load(str(EXTERNAL / "esm2_pertype_150m.npz"), allow_pickle=True)
    X = pt_raw["site_per_type"].astype(np.float64)
    cn = pt_raw["site_counts"].astype(np.float64)
    assert [str(k) for k in pt_raw["keys"]] == df["sequence"].tolist()
    wc = cn * np.array([0.015625, 1.0, 1.0, 0.5, 1.0, 0.015625, 4.0])[None, :]
    X = (np.einsum("nk,nkh->nh", wc, X)
         / np.clip(wc.sum(1, keepdims=True), 1e-9, None)).astype(np.float32)
    te = part == "test"
    seqs_te = df["sequence"][te].tolist()
    yte = df["exp_pI"][te].to_numpy(float)
    # paper reference predictions, aligned on global_idx
    te_idx = df["global_idx"][te].to_numpy()
    paper = pd.read_csv(TABLES / "per_protein_test.csv")
    ref = paper.set_index("global_idx").loc[te_idx, "pI_ESM_GBMS"].to_numpy(float)
    return df, part, X, te, seqs_te, yte, ref


def smoke():
    df, part, X, te, seqs_te, yte, ref = _load()
    tr = part == "train"
    seqs_tr = df["sequence"][tr].tolist()
    Xtr, Xte = X[tr], X[te]

    len_tr = np.array([len(s) for s in seqs_tr])
    len_te = np.array([len(s) for s in seqs_te])
    cases = [
        ("fp32", "short(16)", seqs_te[:16], Xte[:16]),
        ("int8", "short(16)", seqs_te[:16], Xte[:16]),
        ("fp32", "longest-test(windowed)",
         [seqs_te[int(len_te.argmax())]], Xte[int(len_te.argmax())][None]),
        ("fp32", "longest-train(windowed)",
         [seqs_tr[int(len_tr.argmax())]], Xtr[int(len_tr.argmax())][None]),
    ]
    for backend, tag, sqs, refx in cases:
        pipe = PIESMPipeline(backend=backend)
        v = pipe._embed_pool640(sqs)
        dd = np.abs(v.astype(np.float64) - refx.astype(np.float64))
        print(f"[pool] {backend:4s} {tag:28s} len={[len(s) for s in sqs]} "
              f"max|d|={dd.max():.3e} mean|d|={dd.mean():.3e}", flush=True)

    pipe = PIESMPipeline(backend="int8")
    out = pipe.predict(seqs_te[:5])
    for i, o in enumerate(out):
        print(f"[pI] seq{i} L={o['sequence_length']:4d} "
              f"base={o['baseline_pI']:.4f} r={o['residual']:+.4f} "
              f"pI={o['pI']:.4f} exp={yte[i]:.2f} ref={ref[i]:.4f}",
              flush=True)


def full():
    _df, _part, _X, _te, seqs_te, yte, ref = _load()

    rm, ma, bi = metrics(yte, ref)
    print(f"ref paper pI_ESM_GBMS    RMSE={rm:.4f} MAE={ma:.4f} "
          f"bias={bi:+.4f} (paper: 0.8160, n={len(yte)})", flush=True)

    for backend in ["int8", "fp32"]:
        pipe = PIESMPipeline(backend=backend)
        t0 = time.time()
        preds = pipe.predict(seqs_te)
        dt = time.time() - t0
        pI = np.array([o["pI"] for o in preds])
        rm, ma, bi = metrics(yte, pI)
        d_ref = float(np.abs(pI - ref).max())
        print(f"{backend:4s} server            RMSE={rm:.4f} MAE={ma:.4f} "
              f"bias={bi:+.4f}  max|d-vs-ref|={d_ref:.2e}  "
              f"{len(seqs_te)} proteins in {dt:.0f}s "
              f"({len(seqs_te)/dt:.1f} prot/s)", flush=True)

    # latency profile (int8), single calls after warm-up
    pipe = PIESMPipeline(backend="int8")
    pipe.predict([seqs_te[0]])
    for L, name in [(100, "100 aa"), (350, "350 aa"), (1022, "1022 aa")]:
        s = seqs_te[0]
        s = (s * (L // len(s) + 1))[:L]
        t0 = time.time()
        for _ in range(3):
            pipe.predict([s])
        print(f"latency {name:8s}: {(time.time()-t0)/3*1000:7.0f} ms/call",
              flush=True)
    # batch of 8 short proteins
    batch = seqs_te[:8]
    t0 = time.time()
    for _ in range(3):
        pipe.predict(batch)
    print(f"batch x8 (median L={int(np.median([len(s) for s in batch]))}): "
          f"{(time.time()-t0)/3*1000:7.0f} ms/batch", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    if not (args.smoke or args.full):
        args.smoke = True
    if args.smoke:
        smoke()
    if args.full:
        full()
