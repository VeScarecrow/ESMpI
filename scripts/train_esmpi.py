# -*- coding: utf-8 -*-
"""Train ESMpI and the three baselines on the pIDB split, then score them.

Input   data/derived/{dataset,features,pidb_split}.csv, data/derived/pka_gbms.json
        data/external/pertype_esm2150m.npz
        data/derived/nested_cv/esm2150m__GBMS_pIDB.csv   (winner weights)
Output  results/tables/esmpi_metrics.csv        IPC / IPC2 / GBMS / ESMpI / IPC2.svr.19
        results/tables/per_protein_test.csv     held-out predictions
        results/tables/oof_train.csv            5-fold out-of-fold predictions

Model development uses 5-fold out-of-fold predictions on the training
partition only; the held-out partition is predicted once, from a model refit
on all of the training data.  ESMpI = GBMS pKa baseline + ESM-2 150M residual
SVR, pooling the per-residue-type embeddings with the nested-CV weights.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmpi import model as M  # noqa: E402
from esmpi.baselines import physical_baselines  # noqa: E402
from esmpi.dataset import (DERIVED, TABLES, counts_of, load_master,  # noqa: E402
                           load_pi_scale, load_split)
from esmpi.embeddings import load_pertype, pool  # noqa: E402
from esmpi.predict import winner_weights  # noqa: E402
from gbms import solve_pi_model  # noqa: E402

METHODS = [("pI_IPC", "IPC"), ("pI_IPC2", "IPC2"), ("pI_GBMS", "GBMS"),
           ("pI_ESM_GBMS", "ESMpI"), ("pI_F19", "IPC2.svr.19")]


def main() -> None:
    frame = load_master()
    part = load_split("pidb").reindex(frame["global_idx"]).to_numpy()
    features = pd.read_csv(DERIVED / "features.csv")
    assert np.array_equal(features["global_idx"].to_numpy(),
                          frame["global_idx"].to_numpy()), "features are misaligned"

    y = frame["exp_pI"].to_numpy(float)
    counts = counts_of(frame)
    pka = load_pi_scale("pidb")
    pt, cn = load_pertype("ESM2-150M", frame["sequence"].tolist())
    X = pool(pt, cn, winner_weights()).astype(np.float32)

    base_ipc = physical_baselines(frame)["IPC"]
    base_ipc2 = features["pI_IPC2_protein"].to_numpy(float)
    base_gbms = solve_pi_model(pka, counts)
    weights = M.sample_weight(y)
    train, test = part == "train", part == "test"
    F19 = features[M.F19].to_numpy(float)

    oof = {"pI_IPC": base_ipc[train], "pI_IPC2": base_ipc2[train],
           "pI_GBMS": base_gbms[train]}
    oof["pI_ESM_GBMS"], cv_esm = M.oof_residual(
        M.make_esm_svr, X[train], y[train] - base_gbms[train], y[train],
        base_gbms[train], weights[train])
    oof["pI_F19"], cv_f19 = M.oof_predict(M.make_f19_svr, F19[train], y[train])

    pred = {"pI_IPC": base_ipc[test], "pI_IPC2": base_ipc2[test],
            "pI_GBMS": base_gbms[test]}
    pred["pI_ESM_GBMS"], _ = M.fit_full_predict(
        M.make_esm_svr, X[train], y[train] - base_gbms[train], weights[train],
        X[test], base_gbms[test])
    svr19 = M.make_f19_svr()
    svr19.fit(F19[train], y[train])
    pred["pI_F19"] = svr19.predict(F19[test])

    table = pd.DataFrame([{"method": name, "n": int(test.sum()),
                           **M.metrics(y[test], pred[column])}
                          for column, name in METHODS])
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "esmpi_metrics.csv", index=False)
    pd.DataFrame({"global_idx": frame["global_idx"][test],
                  "sequence": frame["sequence"][test], "exp_pI": y[test], **pred}
                 ).to_csv(TABLES / "per_protein_test.csv", index=False)
    pd.DataFrame({"global_idx": frame["global_idx"][train],
                  "sequence": frame["sequence"][train], "exp_pI": y[train], **oof}
                 ).to_csv(TABLES / "oof_train.csv", index=False)

    print(f"[train] pIDB-train OOF CV  ESMpI={cv_esm:.4f}  IPC2.svr.19={cv_f19:.4f}")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
