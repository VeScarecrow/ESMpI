# -*- coding: utf-8 -*-
"""Runtime per sequence: the physics baseline against the full ESMpI model.

Times one sequence at a time for three pipelines:
  GBMS pIDB   - Henderson-Hasselbalch pI with the nine-pKa scale fitted on the
                training partition (the ESMpI baseline; near-zero cost)
  ESMpI CPU   - ONNX fp32 ESM-2 150M (server backend) + GBMS baseline
                + nested-CV pooling weights + residual SVR
  ESMpI GPU   - torch fp32 ESM-2 150M on CUDA + the same pooling + SVR + pI

Both ESMpI curves use the same configuration (esm2150m__GBMS_pIDB) at the same
numerical precision (float32), so the CPU/GPU difference reflects hardware
throughput rather than quantization.

Each sequence is measured ``--reps`` times (default 3) in shuffled order and
its median is kept; the process is pinned to four cores at normal priority so
transient OS scheduling does not smear the length scaling.

The CPU/GPU difference is dominated by the ESM-2 forward pass; the pooling,
SVR and pI steps are identical and negligible.  Outputs:
  results/tables/runtime.csv
  results/figures/runtime.png|pdf

The committed ``runtime.csv`` is a frozen snapshot measured on the reference
workstation; timings are machine-specific, so the figure is drawn from that
snapshot with ``--replot``.  Re-measuring on the same hardware class (4 pinned
CPU cores, one consumer GPU) needs torch + transformers with a cached
facebook/esm2_t30_150M_UR50D.

Usage  python -m scripts.benchmark_runtime [--limit N]
       python -m scripts.benchmark_runtime --replot   # redraw from frozen CSV
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from esmpi.dataset import DERIVED, FIGURES, TABLES  # noqa: E402
from gbms import count_ionizable, solve_pi  # noqa: E402
from esmpi.bundle import load_model  # noqa: E402

SERVER = ROOT / "server"
sys.path.insert(0, str(SERVER))

MODEL_PATH = DERIVED / "models" / "esm2150m__GBMS_pIDB.joblib"
# GBMS pKa re-optimized on pIDB-train, order [N_TER, C_TER, D, E, H, K, C, Y, R]
_gbms = json.loads((DERIVED / "pka_gbms.json").read_text(encoding="utf-8"))["pka"]
PKA_GBMS = np.asarray(
    [_gbms[k] for k in ("N_TER", "C_TER", "asp", "glu", "his", "lys",
                        "cys", "tyr", "arg")], dtype=np.float64)

DPI = 300
LIMIT = None
if "--limit" in sys.argv:
    LIMIT = int(sys.argv[sys.argv.index("--limit") + 1])
# Repeated measurements per sequence: the per-sequence median suppresses
# OS-scheduling/thermal spikes that otherwise scatter single-shot timings.
REPEATS = 3
if "--reps" in sys.argv:
    REPEATS = int(sys.argv[sys.argv.index("--reps") + 1])


def _median_loop(call, n, reps, seed=12345):
    """Time ``call(i)`` for every i, ``reps`` shuffled passes, return medians."""
    acc = [[] for _ in range(n)]
    order = np.arange(n)
    rng = np.random.RandomState(seed)
    gc.disable()
    try:
        for _ in range(reps):
            rng.shuffle(order)
            for i in order:
                t0 = time.perf_counter()
                call(int(i))
                acc[int(i)].append(time.perf_counter() - t0)
    finally:
        gc.enable()
    return np.array([float(np.median(a)) for a in acc])


def _pin_process():
    """Pin to a fixed core set (normal priority) to cut scheduler jitter."""
    try:
        import psutil
        p = psutil.Process()
        n = min(4, (os.cpu_count() or 4))
        p.cpu_affinity(list(range(n)))
        p.nice(psutil.NORMAL_PRIORITY_CLASS)
        print(f"[runtime] pinned to {n} cores, normal priority", flush=True)
    except Exception as exc:            # pragma: no cover - best effort
        print(f"[runtime] could not pin process: {exc}", flush=True)


def test_sequences():
    ds = pd.read_csv(DERIVED / "dataset.csv")
    part = pd.read_csv(DERIVED / "pidb_split.csv")
    te = part[part.part == "test"][["global_idx"]]
    d = ds.merge(te, on="global_idx")
    d = d.sort_values("length").reset_index(drop=True)
    if LIMIT:
        d = d.iloc[:LIMIT].reset_index(drop=True)
    return d


def time_gbms(seqs):
    counts = [count_ionizable([s]) for s in seqs]
    return _median_loop(lambda i: solve_pi(PKA_GBMS, counts[i]),
                        len(seqs), 9)


def time_cpu(seqs, bundle):
    from app.pipeline import PIESMPipeline
    from app.physics import residue_counts, compute_pi
    from app import config as Cfg
    pipe = PIESMPipeline(backend="fp32")
    # Reconfigure the ONNX pipeline to the latest ESMpI: GBMS (pIDB) physical
    # baseline, nested-CV pooling weights and the GBMS residual SVR from the
    # saved bundle (the ONNX encoder supplies the per-type embeddings).
    pipe.w = np.asarray(bundle["weights"], dtype=np.float64)
    svr = bundle["pipeline"]

    def one(s):
        v = pipe._embed_pool640([s])
        residual = svr.predict(v)
        counts = residue_counts(s)[None, :]
        base = compute_pi(PKA_GBMS, counts, Cfg.PH_LOW, Cfg.PH_HIGH,
                          Cfg.PH_TOL, Cfg.PH_MAX_ITERS)
        return base + residual

    for s in seqs[:3]:               # warmup
        one(s)
    return _median_loop(lambda i: one(seqs[i]), len(seqs), REPEATS)


def time_gpu(seqs, bundle):
    import torch
    from transformers import AutoModel, AutoTokenizer
    name = "facebook/esm2_t30_150M_UR50D"
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    model = AutoModel.from_pretrained(name, local_files_only=True).to("cuda").eval()
    from app import config as Cfg
    svr = bundle["pipeline"]
    w = np.asarray(bundle["weights"], dtype=np.float64)
    lut = np.full(128, -1, dtype=np.int64)
    for k, ch in enumerate(Cfg.SITE7):
        lut[ord(ch)] = k

    def one(seq):
        enc = tok(seq, return_tensors="pt")
        ids = enc["input_ids"].to("cuda")
        am = enc["attention_mask"].to("cuda")
        with torch.no_grad():
            h = model(input_ids=ids, attention_mask=am).last_hidden_state
        h = h[0, 1:1 + len(seq), :].float().cpu().numpy().astype(np.float64)
        H = h.shape[1]
        typ = lut[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
        hit = typ >= 0
        pt = np.zeros((7, H)); cn = np.zeros(7)
        np.add.at(pt, typ[hit], h[hit])
        cn = np.bincount(typ[hit], minlength=7).astype(np.float64)
        pt = np.where(cn[:, None] > 0, pt / np.maximum(cn[:, None], 1.0), 0.0)
        wc = cn * w
        v = (wc[:, None] * pt).sum(0) / max(wc.sum(), 1e-9)
        residual = svr.predict(v[None, :].astype(np.float32))
        solve_pi(PKA_GBMS, count_ionizable([seq]))  # physical baseline
        return residual

    for s in seqs[:3]:
        one(s)

    def timed(i):
        torch.cuda.synchronize()
        one(seqs[i])
        torch.cuda.synchronize()

    return _median_loop(timed, len(seqs), REPEATS)


def plot_runtime(df, stem="runtime", logy=True):
    lens = df.length.to_numpy(float)
    t_gbms = df.time_gbms.to_numpy(float)
    t_cpu = df.time_cpu.to_numpy(float)
    t_gpu = df.time_gpu.to_numpy(float)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.linewidth": 1.58, "xtick.major.width": 1.58,
        "ytick.major.width": 1.58,
        "xtick.major.size": 5, "ytick.major.size": 5, "font.size": 15,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    series = [("GBMS", t_gbms, "#B3B3B3", "s"),
              ("ESMpI", t_cpu, "#3A6EA5", "D"),
              ("ESMpI GPU", t_gpu, "#D64545", "o")]
    for lab, t, col, mk in series:
        # 1.5x larger markers than the previous s=15, fully opaque
        ax.scatter(lens, t, s=22.5, marker=mk, facecolor=col, edgecolor=col,
                   linewidths=0.3, alpha=1.0, label=lab)
    ax.set_xlabel("Sequence length", fontsize=16)
    ax.set_ylabel("Time (s)", fontsize=16)
    ax.set_xlim(100, max(lens.max(), 100) + 50)
    if logy:
        ax.set_yscale("log")
        tmin = min(t_gbms.min(), t_gpu.min(), t_cpu.min())
        ax.set_ylim(tmin * 0.6, max(t_cpu.max(), t_gpu.max()) * 1.5)
    else:
        ax.set_ylim(0, max(t_cpu.max(), t_gpu.max()) * 1.08)
    ax.tick_params(labelsize=14)
    # legend sits inside the empty band between the GBMS and GPU point clouds,
    # pulled left of the sparse right-edge clusters and vertically centered
    # so it keeps a clear margin from both clouds
    ax.legend(loc="center", bbox_to_anchor=(0.78, 0.36), frameon=False,
              fontsize=17, markerscale=2.0,
              handletextpad=0.4, labelspacing=0.40)
    for sp in ax.spines.values():
        sp.set_linewidth(1.58)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(str(FIGURES / f"{stem}.{ext}"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[runtime] wrote {stem}  median CPU={np.median(t_cpu):.3f}s "
          f"GPU={np.median(t_gpu):.3f}s  GBMS(pIDB)={np.median(t_gbms)*1e6:.0f}us",
          flush=True)


def main():
    if "--replot" in sys.argv:
        plot_runtime(pd.read_csv(TABLES / "runtime.csv"))
        return
    bundle = load_model(MODEL_PATH)
    _pin_process()
    d = test_sequences()
    seqs = d.sequence.tolist()
    lens = d.length.to_numpy(float)
    print(f"[runtime] {len(seqs)} pIDB-test sequences, {REPEATS} repeats "
          f"(per-sequence median)", flush=True)
    t_gbms = time_gbms(seqs)
    print("[runtime] GBMS (pIDB) timed", flush=True)
    t_cpu = time_cpu(seqs, bundle)
    print("[runtime] ESMpI CPU timed", flush=True)
    t_gpu = time_gpu(seqs, bundle)
    print("[runtime] ESMpI GPU timed", flush=True)

    df = pd.DataFrame({"global_idx": d.global_idx, "length": lens,
                       "time_gbms": t_gbms, "time_cpu": t_cpu,
                       "time_gpu": t_gpu})
    df.to_csv(TABLES / "runtime.csv", index=False)
    plot_runtime(df)


if __name__ == "__main__":
    main()
