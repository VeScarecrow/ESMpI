# -*- coding: utf-8 -*-
"""How much does the ESM correction add on top of each pKa scale?

For every scale in ``PKA_ORDER`` the physics-only pI and the pI after adding
the ESM-2 150M residual correction are scored on the held-out partition.  The
correction pools the per-type embeddings with the winner weights of the
matching nested-CV run (``data/derived/nested_cv``), so each row is the best
that scale can do with the same encoder.

Output  results/tables/scale_gain.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmpi import model as M  # noqa: E402
from esmpi.baselines import PKA_ORDER, physical_baselines  # noqa: E402
from esmpi.dataset import DERIVED, TABLES, load_master, load_split  # noqa: E402
from esmpi.embeddings import ION, load_pertype, pool  # noqa: E402
from gbms.scale import scale_slug  # noqa: E402

ENCODER = "ESM2-150M"
RESULTS = DERIVED / "nested_cv"
# A refit reproduces the archived test RMSE to ~1e-5 (BLAS threading noise);
# 1e-4 is a safe guard against a real mismatch.
TOLERANCE = 1e-4


def main() -> None:
    df = load_master()
    seqs = df.sequence.tolist()
    sequence_index = {s: i for i, s in enumerate(seqs)}
    y = df.exp_pI.to_numpy(float)
    part = load_split("pidb").reindex(df.global_idx).to_numpy()
    train, test = np.where(part == "train")[0], np.where(part == "test")[0]
    sample_weight = M.sample_weight(y)
    baselines = physical_baselines(df)

    class_a = pd.read_csv(DERIVED / "external_methods.csv")
    mask = df.global_idx.isin(
        class_a.loc[class_a.conf_class == "A", "global_idx"]).to_numpy()
    if mask.sum() != 51 or (part[mask] != "test").any():
        raise ValueError("the experimental-structure subset must be 51 held-out proteins")

    pt, cn = load_pertype(ENCODER, seqs, sequence_index)
    rows = []
    for pka_set in PKA_ORDER:
        stored = pd.read_csv(RESULTS / f"esm2150m__{scale_slug(pka_set)}.csv").iloc[0]
        weights = np.array([stored[f"w_{t}"] for t in ION], dtype=float)
        base = baselines[pka_set]
        X = pool(pt, cn, weights)
        est = M.make_esm_svr()
        est.fit(X[train], (y - base)[train], svr__sample_weight=sample_weight[train])
        pred = base[test] + np.asarray(est.predict(X[test]))

        repro = M.metrics(y[test], pred)["RMSE"]
        if abs(repro - stored.test_rmse) > TOLERANCE:
            raise ValueError(f"{pka_set}: refit test {repro:.6f} != stored "
                             f"{stored.test_rmse:.6f}")

        in51 = np.where(mask[test])[0]
        y51 = y[test][in51]
        rows.append({
            "pka_set": pka_set,
            "physics_396": M.metrics(y[test], base[test])["RMSE"],
            "esm_396": M.metrics(y[test], pred)["RMSE"],
            "physics_51": M.metrics(y51, base[test][in51])["RMSE"],
            "esm_51": M.metrics(y51, pred[in51])["RMSE"],
        })
    gains = pd.DataFrame(rows)
    gains["gain_396"] = gains.physics_396 - gains.esm_396
    gains["gain_51"] = gains.physics_51 - gains.esm_51
    gains.to_csv(TABLES / "scale_gain.csv", index=False)
    print(gains.round(4).to_string(index=False))
    print(f"[gain] {len(gains)} scales -> results/tables/scale_gain.csv")


if __name__ == "__main__":
    main()
