# -*- coding: utf-8 -*-
"""Score ESMpI against published tools on the held-out proteins.

Third-party pI predictions are archived snapshots: the web services cannot be
re-run offline, so their outputs are frozen under ``data/external/legacy`` and
only re-used, never re-submitted.  Every archived file is re-anchored to the
master table by exact sequence match (or by the index recorded at freeze time)
and the experimental pI values are asserted to agree, so a silent mis-join is
impossible.  The structure-based rows pass an extra integrity check: the
Thurlkill pI, fully determined by its published scale, is recomputed here and
must agree with the archived ``M0_THURL`` column.

Outputs
  data/derived/external_methods.csv         archived predictions, master keys
  results/tables/method_comparison.csv      all methods, held-out proteins
  results/tables/method_comparison_structure51.csv   experimental-structure subset
  results/tables/ipc75_trained_methods.csv  baselines trained on the IPC 75% pool
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmpi import model as M  # noqa: E402
from esmpi.baselines import physical_baselines  # noqa: E402
from esmpi.dataset import (DERIVED, EXTERNAL, TABLES, counts_of,  # noqa: E402
                           load_master, load_split)
from gbms import SCALES, normalize_sequence, solve_pi  # noqa: E402

LEG = EXTERNAL / "legacy"

# Reporting order: physical baselines, learned models, structure-based tools.
ORDER = ["IPC", "IPC2", "IPC2.svr.19", "pKALM", "KaML-ESM2",
         "PropKa", "PypKa", "DeepKa", "ESMpI"]


def metrics_on(y, pred, ok=None):
    v = np.asarray(pred, float)
    good = np.isfinite(v)
    if ok is not None:
        good &= np.asarray(ok, bool)
    return {"n": int(good.sum()), **M.metrics(y[good], v[good])}


def main() -> None:
    df = load_master()
    part = load_split("pidb").reindex(df.global_idx).to_numpy()
    test = part == "test"
    y = df.exp_pI.to_numpy(float)

    # ---- 1. legacy crosswalk, anchored on the sequence ---------------------
    leg = pd.read_csv(LEG / "split_legacy.csv")
    leg["key"] = leg["sequence"].map(normalize_sequence)
    df["key"] = df["sequence"].map(normalize_sequence)
    assert leg["key"].is_unique and df["key"].is_unique
    assert set(leg["key"]) == set(df["key"])

    lk = leg.set_index("key").loc[df["key"]]
    assert np.allclose(lk["exp_pI"].to_numpy(float), df["exp_pI"].to_numpy(float),
                       atol=1e-6), "legacy/canonical experimental pI disagree"

    # ---- 2. structure predictions on the available structure ---------------
    # Experimental PDB where available (all 51 class-A proteins), otherwise
    # AlphaFold2; missing ionisable groups are filled from the Thurlkill scale.
    ext = pd.read_csv(LEG / "merged2324_structure_methods.csv")
    j = pd.DataFrame({"track": lk["track"].to_numpy(),
                      "seq_no": lk["seq_no"].to_numpy(),
                      "exp_pI": df["exp_pI"].to_numpy()}).merge(
        ext, on=["track", "seq_no"], how="left", suffixes=("", "_ext"))
    assert len(j) == len(df)
    assert np.allclose(j["exp_pI"].to_numpy(float), j["exp_pI_ext"].to_numpy(float),
                       atol=1e-6), "(track, seq_no) join misaligned"

    out = pd.DataFrame({"global_idx": df["global_idx"],
                        "track": lk["track"].to_numpy(),
                        "seq_no": lk["seq_no"].to_numpy(),
                        "pI_DeepKa_AF2": j["M1_DeepKa_Thurl"].to_numpy(),
                        "pI_PropKa_AF2": j["M2_PropKa_Thurl"].to_numpy()})

    out["pI_Thurlkill"] = solve_pi(SCALES["Thurlkill"], counts_of(df))
    thurl_full = solve_pi(SCALES["Thurlkill"], counts_of(df), lo=0.0, hi=14.0)
    base_ok = np.abs(thurl_full - j["M0_THURL"].to_numpy()) < 0.01
    print(f"[external] structure archive: {int((~base_ok).sum())} proteins fail "
          f"the Thurlkill anchor")

    # Archived rows attached to the wrong structure file are replaced by the
    # recomputed values in the corrections file (see data/external/SOURCES.md).
    corr = pd.read_csv(LEG / "structure_methods_corrections.csv")
    c = out[["global_idx", "track", "seq_no"]].merge(
        corr[["track", "seq_no", "pI_DeepKa_AF2", "pI_PropKa_AF2", "status"]],
        on=["track", "seq_no"], how="left")
    assert len(c) == len(out)
    hit = c["status"].notna().to_numpy()
    out.loc[hit, "pI_DeepKa_AF2"] = c.loc[hit, "pI_DeepKa_AF2"].to_numpy()
    out.loc[hit, "pI_PropKa_AF2"] = c.loc[hit, "pI_PropKa_AF2"].to_numpy()
    out["struct_verified"] = base_ok | (hit & (c["status"] == "corrected").to_numpy())
    out.loc[hit & (c["status"] == "unavailable").to_numpy(), "struct_verified"] = False

    sub = pd.read_csv(LEG / "structure_subset.csv")
    s = out[["global_idx", "track", "seq_no"]].merge(
        sub[["track", "seq_no", "conf_class"]], on=["track", "seq_no"], how="left")
    assert len(s) == len(out)
    out["conf_class"] = s["conf_class"].to_numpy()
    n_a = int((out["conf_class"] == "A").sum())
    assert n_a == 51, "class-A subset changed"
    print(f"[external] class-A experimental-structure proteins: n={n_a}")

    # ---- 3. pKALM (official IPC75-trained model, web-service snapshot) -----
    a = pd.read_csv(LEG / "pkalm_per_protein.csv").set_index("global_idx")
    assert a.index.isin(leg["global_idx"]).all(), "unknown legacy index"
    keymap = leg.set_index("global_idx")["key"]
    canon = keymap.loc[a.index].map(dict(zip(df["key"], df["global_idx"])))
    assert canon.notna().all() and canon.is_unique
    ref = df.set_index("global_idx").loc[canon.to_numpy(), "exp_pI"].to_numpy()
    assert np.allclose(ref, a["exp_pI"].to_numpy(float), atol=1e-6)
    out["pI_pKALM"] = out["global_idx"].map(
        pd.Series(a["pI_pKALM"].to_numpy(), index=canon.to_numpy()))

    # ---- 3b. pKALM retrained on the training block ------------------------
    pk = pd.read_csv(LEG / "pkalm_retrained_per_protein.csv")
    assert len(pk) == 396 and set(pk.global_idx) == set(df.global_idx[test])
    assert np.allclose(pk.exp_pI.to_numpy(float), y[test], atol=1e-6)
    out["pI_pKALM_retrained"] = out["global_idx"].map(
        pd.Series(pk.pred_pKALM_retrained.to_numpy(),
                  index=pk.global_idx.to_numpy()))

    # ---- 3c. KaML-ESM2 per-protein pI (archived server / CLI run) ----------
    km = pd.read_csv(LEG / "kaml_per_protein.csv")
    assert km.global_idx.is_unique
    ref = df.set_index("global_idx").loc[km.global_idx, "exp_pI"].to_numpy(float)
    assert np.allclose(ref, km.exp_pI.to_numpy(float), atol=1e-6)
    assert set(km.global_idx) == set(df.global_idx[test])
    out = out.merge(km[["global_idx", "pI_KaML_ESM2", "source"]].rename(
        columns={"source": "KaML_src"}), on="global_idx", how="left")

    # ---- 3d. PropKa / PypKa / DeepKa on official AF2 models ---------------
    of = pd.read_csv(LEG / "structure_official_af2_per_protein.csv")
    assert set(of.canonical_idx) == set(df.global_idx[test])
    assert np.allclose(of.exp_pI.to_numpy(float), y[of.canonical_idx.to_numpy()],
                       atol=1e-6)
    ok_af2 = of.set_index("canonical_idx")
    for col in ["pI_PropKa", "pI_PypKa", "pI_DeepKa"]:
        out[f"{col}_officialAF2"] = out["global_idx"].map(
            pd.Series(ok_af2[col].to_numpy(), index=ok_af2.index.to_numpy()))

    # ---- 3e. PypKa on the best available structure ------------------------
    # ``pI_clean`` is the curated column: experimental PDB entries where
    # PypKa succeeded, the single-chain retry for the protein whose primary
    # PDB file failed, and AlphaFold models elsewhere (unused here).
    py = pd.read_csv(LEG / "pypka_best_per_protein.csv")
    assert py.canonical_idx.is_unique
    assert np.allclose(py.exp_pI.to_numpy(float),
                       y[py.canonical_idx.to_numpy()], atol=1e-6)
    out["pI_PypKa_best"] = out["global_idx"].map(
        pd.Series(py.pI_clean.to_numpy(float),
                  index=py.canonical_idx.to_numpy()))

    DERIVED.mkdir(parents=True, exist_ok=True)
    out.to_csv(DERIVED / "external_methods.csv", index=False)

    # ---- 4. held-out comparison (all methods) -----------------------------
    ours = pd.read_csv(TABLES / "esmpi_metrics.csv").set_index("method")
    baselines = physical_baselines(df)
    pp = pd.read_csv(TABLES / "per_protein_test.csv").set_index("global_idx")
    te_out = out.set_index("global_idx").loc[df.global_idx[test]]

    rows1 = {
        "IPC": metrics_on(y[test], baselines["IPC"][test]),
        "IPC2": metrics_on(y[test], pp.pI_IPC2),
        "IPC2.svr.19": metrics_on(y[test], pp.pI_F19),
        "pKALM": metrics_on(y[test], te_out.pI_pKALM_retrained),
        "KaML-ESM2": metrics_on(y[test], te_out.pI_KaML_ESM2),
        "PropKa": metrics_on(y[test], te_out.pI_PropKa_officialAF2),
        "PypKa": metrics_on(y[test], te_out.pI_PypKa_officialAF2),
        "DeepKa": metrics_on(y[test], te_out.pI_DeepKa_officialAF2),
        "ESMpI": metrics_on(y[test], pp.pI_ESM_GBMS),
    }
    tab1 = pd.DataFrame([{"method": m, **rows1[m]} for m in ORDER])
    tab1.to_csv(TABLES / "method_comparison.csv", index=False)
    print(tab1.round(4).to_string(index=False))

    # ---- 5. class-A experimental-structure subset -------------------------
    in51 = (out["conf_class"] == "A").to_numpy() & test
    y51 = y[in51]
    o51 = out.set_index("global_idx").loc[df.global_idx[in51]]
    rows2 = {
        "IPC": metrics_on(y51, baselines["IPC"][in51]),
        "IPC2": metrics_on(y51, pp.pI_IPC2.reindex(df.global_idx[in51])),
        "IPC2.svr.19": metrics_on(y51, pp.pI_F19.reindex(df.global_idx[in51])),
        "pKALM": metrics_on(y51, o51.pI_pKALM),
        "KaML-ESM2": metrics_on(y51, o51.pI_KaML_ESM2),
        "PropKa": metrics_on(y51, o51.pI_PropKa_AF2),
        "PypKa": metrics_on(y51, o51.pI_PypKa_best),
        "DeepKa": metrics_on(y51, o51.pI_DeepKa_AF2),
        "ESMpI": metrics_on(y51, pp.pI_ESM_GBMS.reindex(df.global_idx[in51])),
    }
    tab2 = pd.DataFrame([{"method": m, **rows2[m]} for m in ORDER])
    assert (tab2.n == 51).all(), f"the structure subset must cover all 51: {tab2.n.tolist()}"
    tab2.to_csv(TABLES / "method_comparison_structure51.csv", index=False)
    print(tab2.round(4).to_string(index=False))

    # ---- 6. baselines trained on the IPC 75% pool -------------------------
    # Both baselines are trained on IPC_protein_75 as partitioned by the
    # archived release (the legacy table's orig_part; the official files ship
    # a different 75/25 assignment of the same 2,324 proteins).  Both pools
    # overlap the held-out set, which is exactly what this control shows.
    legacy_part = pd.read_csv(LEG / "split_legacy.csv")
    pub75 = legacy_part.set_index("global_idx").orig_part.reindex(
        df.global_idx).to_numpy() == "train75"
    F19 = read_F19(df)
    est = M.make_f19_svr()
    est.fit(F19[pub75], y[pub75])
    svr19_pred = est.predict(F19[test])
    rows5 = [
        {"method": "IPC2.svr.19", **metrics_on(y[test], svr19_pred)},
        {"method": "pKALM", **metrics_on(y[test], te_out.pI_pKALM)},
    ]
    pd.DataFrame(rows5).to_csv(TABLES / "ipc75_trained_methods.csv", index=False)
    print(pd.DataFrame(rows5).round(4).to_string(index=False))


def read_F19(df):
    feats = pd.read_csv(DERIVED / "features.csv")
    assert np.array_equal(feats["global_idx"].to_numpy(), df["global_idx"].to_numpy())
    return feats[M.F19].to_numpy(float)


if __name__ == "__main__":
    main()
