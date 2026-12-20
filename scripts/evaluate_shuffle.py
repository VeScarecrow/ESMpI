# -*- coding: utf-8 -*-
"""Predict pI for composition-preserving sequence shuffles (order control).

Input   data/derived/shuffle_control/sequence_shuffle_esm2150m.npz
            ten shuffled replicates of every held-out protein, embedded with
            ESM-2 150M by ``scripts.shuffle_sequences`` (torch required there)
        data/derived/{dataset,pidb_split}.csv, data/external/pertype_esm2150m.npz
Output  data/derived/shuffle_control/sequence_shuffle_metrics.csv
            one row per replicate: RMSE, gain over the physical baseline, and
            the correlation between the shuffled and true corrections

Shuffling permutes the internal residues but preserves composition, length and
both terminal identities, so the physical baseline is unchanged and only the
ESM term can react to sequence order.  If the correction were a composition
effect, shuffling would leave the error untouched; it does not.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmpi import model as M  # noqa: E402
from esmpi.dataset import (DERIVED, counts_of, load_master,  # noqa: E402
                           load_pi_scale, load_split)
from esmpi.embeddings import load_pertype, pool  # noqa: E402
from esmpi.predict import winner_weights  # noqa: E402
from gbms import solve_pi_model  # noqa: E402

SHUFFLE = DERIVED / "shuffle_control"


def rmse(values):
    return float(np.sqrt(np.mean(np.asarray(values, dtype=float) ** 2)))


def main() -> None:
    df = load_master()
    part = load_split("pidb").reindex(df.global_idx).to_numpy()
    test = np.flatnonzero(part == "test")
    y = df.exp_pI.to_numpy(float)[test]

    with np.load(SHUFFLE / "sequence_shuffle_esm2150m.npz", allow_pickle=False) as z:
        shuffled_pt = z["pt"].astype(np.float64)
        shuffled_cn = z["cn"].astype(np.float64)
        if not np.array_equal(z["global_idx"], df.global_idx.to_numpy()[test]):
            raise ValueError("sequence-shuffle archive is not aligned with the test rows")

    # ESMpI, refit exactly as in scripts.train_esmpi: GBMS baseline, winner
    # pooling weights, SVR residual trained on the training partition.
    pt, cn = load_pertype("ESM2-150M", df["sequence"].tolist())
    w = winner_weights()

    pka = load_pi_scale("pidb")
    base_all = solve_pi_model(pka, counts_of(df))
    base_test = base_all[test]
    y_all = df.exp_pI.to_numpy(float)
    sw = M.sample_weight(y_all)
    X = pool(pt, cn, w).astype(np.float32)
    residual = M.make_esm_svr()
    residual.fit(X[part == "train"], (y_all - base_all)[part == "train"],
                 svr__sample_weight=sw[part == "train"])
    residual_test = np.asarray(residual.predict(X[test]))
    base_rmse = rmse(y - base_test)
    full_rmse = rmse(base_test + residual_test - y)
    full_gain = base_rmse - full_rmse

    if not np.array_equal(shuffled_cn, cn[test]):
        raise ValueError("sequence shuffle changed residue counts")

    rows = []
    for replicate in range(shuffled_pt.shape[0]):
        pred = np.asarray(residual.predict(pool(shuffled_pt[replicate], cn[test], w)))
        prediction = base_test + pred
        rows.append({"replicate": replicate, "rmse": rmse(prediction - y),
                     "gain_vs_physics": base_rmse - rmse(prediction - y),
                     "correction_correlation": float(np.corrcoef(
                         residual_test, pred)[0, 1])})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(SHUFFLE / "sequence_shuffle_metrics.csv", index=False)

    print(f"[shuffle-eval] physics RMSE {base_rmse:.4f}  ESMpI {full_rmse:.4f}  "
          f"gain {full_gain:.4f}")
    print(f"[shuffle-eval] shuffled replicates: RMSE "
          f"{metrics.rmse.mean():.4f} ± {metrics.rmse.std(ddof=1):.4f}  "
          f"retained gain {100 * metrics.gain_vs_physics.mean() / full_gain:.1f}%")
    print(metrics.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
