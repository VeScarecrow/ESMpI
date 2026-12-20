# -*- coding: utf-8 -*-
"""Run ESMpI on the bundled test data and check the result against ours.

This is the reproduction example behind the paper's Reproducibility section.
It needs no GPU and no torch: the model refits itself on the bundled training
partition and predicts the test proteins from their frozen ESM-2 embeddings.

Setup (once):   pip install -r requirements.txt      # Python >= 3.10

Run it from the repository root:
    python Benchmark/run_benchmark.py
or from inside this folder (paths are resolved from the script location):
    python run_benchmark.py

Inputs (provided, self-contained):
    Benchmark/data/pidb_train.csv           1928 training proteins
    Benchmark/data/pidb_test.csv             396 held-out proteins
    Benchmark/data/pidb_test_structure51.csv  the 51-protein structure subset

Outputs (written here):
    Benchmark/output/predictions_test.csv    per-protein pI, all 396
    Benchmark/output/metrics.csv             RMSE / MAE / R2 / outlier rate,
                                             for the 396 and for the 51 subset

Expected result: RMSE 0.8160 on the 396 and 0.6111 on the 51 subset.  Each run
is compared with the reference we shipped in ``Benchmark/expected/``; re-fitting
on a different BLAS build shifts the numbers by well under 1e-3, so a small
difference is expected and reported, not treated as a failure.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH.parents[0]))        # make `import esmpi` work
from esmpi import ESMpI                          # noqa: E402
from esmpi.dataset import load_master, load_split  # noqa: E402
from esmpi.model import metrics                  # noqa: E402

TOL = 1e-3        # refit noise between platforms is far below this


def score(frame: pd.DataFrame, label: str) -> dict:
    """Metrics of the ESMpI_pI column against the measured exp_pI."""
    return {"subset": label, "n": int(len(frame)),
            **metrics(frame["exp_pI"].to_numpy(float),
                      frame["ESMpI_pI"].to_numpy(float))}


def main() -> int:
    train = pd.read_csv(BENCH / "data" / "pidb_train.csv")
    test = pd.read_csv(BENCH / "data" / "pidb_test.csv")
    sub51 = pd.read_csv(BENCH / "data" / "pidb_test_structure51.csv")
    assert len(train) == 1928, f"expected 1928 train proteins, got {len(train)}"
    assert len(test) == 396, f"expected 396 test proteins, got {len(test)}"
    assert len(sub51) == 51, f"expected 51 structure proteins, got {len(sub51)}"
    assert set(train["sequence"]).isdisjoint(test["sequence"]), "train/test overlap"

    # The model refits on the bundled partition; confirm the CSVs shipped here
    # are exactly that data, so these files really are what the model uses.
    master = load_master()
    part = load_split("pidb").reindex(master["global_idx"]).to_numpy()
    assert set(train["sequence"]) == set(master.loc[part == "train", "sequence"]), \
        "pidb_train.csv differs from the bundled train split"
    assert set(test["sequence"]) == set(master.loc[part == "test", "sequence"]), \
        "pidb_test.csv differs from the bundled test split"
    print(f"[benchmark] data verified: {len(train)} train / {len(test)} test / "
          f"{len(sub51)} structure subset, matching the bundled split")

    print("[benchmark] refitting ESMpI on the bundled training partition ...")
    try:
        model = ESMpI.load()                      # offline, ~15 s, no torch
    except FileNotFoundError as exc:
        raise SystemExit(
            f"[benchmark] a bundled input is missing:\n  {exc}\n"
            "Clone the full repository, including data/derived/ and "
            "data/external/ (the frozen ESM-2 embeddings), then re-run.") from exc

    print(f"[benchmark] predicting pI for {len(test)} held-out proteins ...")
    pred = model.predict_frame(test["sequence"].tolist())
    out = pd.DataFrame({
        "global_idx": test["global_idx"],
        "sequence": test["sequence"],
        "exp_pI": test["exp_pI"],
        "IPC_pI": pred["IPC_pI"],
        "GBMS_pI": pred["GBMS_pI"],
        "ESMpI_pI": pred["ESMpI_pI"],
    })
    assert out["ESMpI_pI"].notna().all(), "some test proteins were not predicted"

    (BENCH / "output").mkdir(exist_ok=True)
    out.to_csv(BENCH / "output" / "predictions_test.csv", index=False)

    in51 = out["global_idx"].isin(sub51["global_idx"])
    assert int(in51.sum()) == 51, "the 51 structure proteins must be a subset of the 396"
    table = pd.DataFrame([score(out, "pIDB-test"),
                          score(out[in51], "structure51")])
    table.to_csv(BENCH / "output" / "metrics.csv", index=False)

    print("\n[benchmark] results")
    print(table.round(4).to_string(index=False))

    # ---- compare with the reference we shipped ---------------------------
    verdict = 0
    for name in ("predictions_test.csv", "metrics.csv"):
        ref_path = BENCH / "expected" / name
        if not ref_path.exists():
            continue
        got = pd.read_csv(BENCH / "output" / name)
        ref = pd.read_csv(ref_path)
        num = got.select_dtypes("number").columns.intersection(
            ref.select_dtypes("number").columns)
        diff = (got[num].to_numpy(float) - ref[num].to_numpy(float))
        worst = float(np.nanmax(np.abs(diff))) if diff.size else 0.0
        ok = worst < TOL
        verdict |= 0 if ok else 1
        print(f"[benchmark] {name}: max|difference vs expected| = {worst:.2e} "
              f"({'match' if ok else 'MISMATCH'})")
    print("\n[benchmark] done -> Benchmark/output/")
    return verdict


if __name__ == "__main__":
    raise SystemExit(main())
