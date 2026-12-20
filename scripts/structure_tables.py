# -*- coding: utf-8 -*-
"""Score the structure-based pI predictors (frozen per-protein values).

The third-party structure predictors (DeepKa, PropKa, PypKa) cannot be re-run
offline, so their per-protein pI values are frozen under
``data/external/legacy`` and only the metrics are recomputed here.  The hybrid
protocol replaces the predicted pKa values of Cys, Tyr, Arg and both termini
with the Thurlkill scale, which is why the hybrid and plain rows differ.

  structure_af2_396   hybrid pI on AF2 structures, all held-out proteins
  structure_af2_51    hybrid pI on AF2 structures, experimental-structure subset
  structure_pdb_51    hybrid pI on experimental structures, same subset
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmpi.dataset import EXTERNAL, TABLES, load_master, load_split  # noqa: E402
from gbms import normalize_sequence  # noqa: E402

LEG = EXTERNAL / "legacy"


def table_rows(per_protein: pd.DataFrame, columns) -> pd.DataFrame:
    y = per_protein.exp_pI.to_numpy(float)
    rows = []
    for method, col in columns:
        e = per_protein[col].to_numpy(float) - y
        rows.append({"method": method, "n": int(np.isfinite(e).sum()),
                     "RMSE": round(float(np.sqrt(np.mean(e ** 2))), 3),
                     "MAE": round(float(np.mean(np.abs(e))), 3),
                     "R2": round(float(1 - np.sum(e ** 2)
                                       / np.sum((y - y.mean()) ** 2)), 3),
                     "Pout": round(float(np.mean(np.abs(e) > 0.5)), 3)})
    return pd.DataFrame(rows)


def main() -> None:
    df = load_master()
    part = load_split("pidb").reindex(df.global_idx).to_numpy()
    y = df.exp_pI.to_numpy(float)
    y_by_idx = pd.Series(y, index=df.global_idx)
    seq_to_idx = dict(zip(df.sequence.map(normalize_sequence), df.global_idx))

    # ---- hybrid DEHK protocol, frozen per-protein pI -----------------------
    # Both panels are anchored by exact sequence (the archived file stores the
    # legacy row index for the AF2 panel and a master index for the PDB one).
    # The PDB_51 proteins are a subset of AF2_396, so the same sequence
    # legitimately appears in both panels.
    hyb = pd.read_csv(LEG / "structure_hybrid_per_protein.csv")
    hyb["canonical_idx"] = hyb["seq"].map(normalize_sequence).map(seq_to_idx)
    assert hyb.canonical_idx.notna().all()
    for panel in ("AF2_396", "PDB_51"):
        p = hyb[hyb.panel == panel]
        assert p.canonical_idx.is_unique, panel
        assert np.allclose(p.exp_pI.to_numpy(float),
                           y_by_idx.loc[p.canonical_idx].to_numpy(), atol=1e-6)
    hybrid_cols = [("PropKa", "pI_PropKa_DEHK"), ("DeepKa", "pI_DeepKa_DEHK"),
                   ("pypKa", "pI_PypKa_DEHK"), ("Thurlkill", "pI_Thurlkill")]
    s7 = table_rows(hyb[hyb.panel == "AF2_396"], hybrid_cols)
    s9 = table_rows(hyb[hyb.panel == "PDB_51"], hybrid_cols)

    # ---- official AF2 rerun for the 51 experimental-structure proteins -----
    af2 = pd.read_csv(LEG / "structure_af2_51_per_protein.csv")
    assert np.allclose(af2.exp_pI.to_numpy(float),
                       y_by_idx.loc[af2.canonical_idx].to_numpy(), atol=1e-6)
    s8 = table_rows(af2, [("PropKa", "pI_PropKa"), ("DeepKa", "pI_DeepKa"),
                          ("pypKa", "pI_pypKa"), ("Thurlkill", "pI_Thurlkill")])

    for name, tab, expected in [
            ("structure_af2_396.csv", s7, (0.938, 0.965, 0.953, 0.978)),
            ("structure_af2_51.csv", s8, (0.795, 0.708, 0.757, 0.674)),
            ("structure_pdb_51.csv", s9, (0.619, 0.669, 0.604, 0.672))]:
        tab.to_csv(TABLES / name, index=False)
        got = tab.RMSE.tolist()
        if max(abs(g - e) for g, e in zip(got, expected)) > 5e-4:
            raise ValueError(f"{name}: RMSE {got} diverges from the published "
                             f"{list(expected)}")
        print(f"[structures] {name}\n{tab.to_string(index=False)}")


if __name__ == "__main__":
    main()
