# -*- coding: utf-8 -*-
"""
CPU latency micro-benchmark for the int8 ONNX model.

    python tools/bench_latency.py --threads 4 --winbatch 8

Prints median latency per call (3 timed runs after 1 warm-up) for single
sequences of several lengths and for multi-protein batches. Run with several
--threads values to find the optimum on the target machine (more threads is
not always faster for small batches).
"""
import os
import sys
import time
import argparse

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
SERVER_ROOT = os.path.dirname(HERE)
sys.path.insert(0, SERVER_ROOT)

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--winbatch", type=int, default=8)
args = ap.parse_args()

os.environ["ESMPI_THREADS"] = str(args.threads)
os.environ["ESMPI_WINBATCH"] = str(args.winbatch)
os.environ["ESMPI_BACKEND"] = "int8"

import numpy as np  # noqa: E402
from app.pipeline import PIESMPipeline  # noqa: E402

pipe = PIESMPipeline()
print(f"threads={args.threads} winbatch={args.winbatch} "
      f"logical_cpus={os.cpu_count()} backend={pipe.backend}", flush=True)

# realistic-ish sequences of exact target lengths
base = ("MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVA"
        "DALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLD"
        "KFLASVSTVLTSKYR")


def seq_of(L):
    return (base * (L // len(base) + 1))[:L]


def timed(fn, reps=3):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.time()
        fn()
        ts.append(time.time() - t0)
    return np.median(ts) * 1000


for L in [100, 350, 700, 1022]:
    s = seq_of(L)
    ms = timed(lambda: pipe.predict([s]), reps=3)
    print(f"single  L={L:4d} : {ms:8.0f} ms/call", flush=True)

for B in [4, 8, 16]:
    seqs = [seq_of(350) for _ in range(B)]
    ms = timed(lambda: pipe.predict(seqs), reps=3)
    print(f"batch   B={B:2d} (L=350): {ms:8.0f} ms/batch "
          f"({B/ms*1000:.1f} prot/s)", flush=True)
