# -*- coding: utf-8 -*-
"""Check the structure inputs of the experimental-structure subset.

The 51 proteins here are the held-out proteins whose experimental structure is
better than 3.0 A with a complete chain.  Two structure sets ship with the
repository under ``data/structures``:

  af2/g<legacy>.pdb   official AlphaFold DB model (one per protein, 51/51)
  pdb/g<legacy>.pdb   experimental entry retained by the structure pipeline
                      (51/51; seven cover <95% of the sequence, see SOURCES.md)

File names carry the *legacy* row index of the archived structure pipeline,
which is not the master ``global_idx``: the crosswalk is the archived
``(track, seq_no)`` pair, and this stage asserts it against the independent
crosswalk stored in ``structure_af2_51_per_protein.csv``.  Every model is also
checked against the sequence it is supposed to represent.

Input   data/structures/{af2,pdb}/g*.pdb
        data/external/legacy/{structure_subset,structure_af2_51_per_protein}.csv
        data/derived/{dataset,pidb_split}.csv
Output  data/derived/structure_manifest.csv   one row per structure file
        data/derived/pidb_test_structure51.csv    the 51 proteins with their files

The structure pI values themselves are archived: PropKa, PypKa and DeepKa are
external predictors that cannot be re-run offline, so
``scripts/structure_tables.py`` only scores their frozen per-protein output.
What is reproducible here is the input side: which structure belongs to which
protein and how well it covers it.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd
from Bio.PDB import PDBParser, PPBuilder

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmpi.dataset import DERIVED, EXTERNAL, ROOT, load_master, load_split  # noqa: E402
from esmpi.homology import identity, new_aligner  # noqa: E402

STRUCT = ROOT / "data" / "structures"
LEG = EXTERNAL / "legacy"
PARSER = PDBParser(QUIET=True)


def chain_sequence(path: Path):
    """Longest polymer chain of a PDB file as (sequence, chain id, residues)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = next(iter(PARSER.get_structure(path.stem, str(path))))
    best = None
    for chain in model:
        for pp in PPBuilder().build_peptides(chain):
            if best is None or len(pp) > len(best[1]):
                best = (chain.id, pp)
    if best is None:
        raise ValueError(f"{path}: no polymer chain")
    return str(best[1].get_sequence()), best[0], len(best[1])


def coverage(model_sequence: str, reference: str) -> float:
    """Identity of the modelled chain to the reference sequence."""
    return identity(new_aligner().align(model_sequence, reference)[0])


def class_a_table(df: pd.DataFrame) -> pd.DataFrame:
    """Resolve the 51 experimental-structure proteins to (canonical, legacy) indices."""
    leg = pd.read_csv(LEG / "split_legacy.csv")
    lk = leg.set_index(leg["sequence"].str.upper()).loc[df["sequence"].str.upper()]
    own = pd.DataFrame({"global_idx": df["global_idx"].to_numpy(),
                        "track": lk["track"].to_numpy(),
                        "seq_no": lk["seq_no"].to_numpy()})
    sub = pd.read_csv(LEG / "structure_subset.csv")
    m = own.merge(sub[["track", "seq_no", "global_idx"]].rename(
        columns={"global_idx": "legacy_idx"}), on=["track", "seq_no"], how="left")
    a = m[m.legacy_idx.notna()].copy()
    a["legacy_idx"] = a["legacy_idx"].astype(int)

    # Independent crosswalk of the structure archive, used as an anchor.
    arch = pd.read_csv(LEG / "structure_af2_51_per_protein.csv")
    assert set(a.global_idx) == set(arch.canonical_idx), "experimental-structure crosswalk drift"
    assert set(a.legacy_idx) == set(arch.legacy_idx), "legacy index drift"
    return a


def main() -> None:
    df = load_master()
    part = load_split("pidb").reindex(df.global_idx).to_numpy()
    seq_of = dict(zip(df.global_idx, df.sequence))
    pI_of = dict(zip(df.global_idx, df.exp_pI))

    a = class_a_table(df)
    assert len(a) == 51, f"experimental-structure subset changed: n={len(a)}"
    assert (part[a.global_idx.to_numpy()] == "test").all(), \
        "these proteins must lie in the held-out partition"
    print(f"[structures] experimental-structure subset: n={len(a)}")

    rows = []
    for r in a.itertuples(index=False):
        reference = seq_of[r.global_idx]
        for kind in ("af2", "pdb"):
            path = STRUCT / kind / f"g{r.legacy_idx}.pdb"
            if not path.exists():
                continue
            seq, chain, residues = chain_sequence(path)
            rows.append({"global_idx": r.global_idx, "legacy_idx": r.legacy_idx,
                         "track": r.track, "seq_no": r.seq_no, "kind": kind,
                         "chain": chain, "residues": residues,
                         "length": len(reference),
                         "identity": round(coverage(seq, reference), 4),
                         "file": path.relative_to(ROOT).as_posix()})
    man = pd.DataFrame(rows)

    n_af2 = int((man.kind == "af2").sum())
    n_pdb = int((man.kind == "pdb").sum())
    assert n_af2 == 51, f"AlphaFold models missing: {n_af2}/51"
    missing = sorted(set(a.legacy_idx) - set(man.loc[man.kind == "pdb", "legacy_idx"]))
    print(f"[structures] AlphaFold2 {n_af2}/51, experimental PDB {n_pdb}/51, "
          f"no PDB file: {missing}")
    af2 = man[man.kind == "af2"]
    if (af2.identity < 0.95).any():
        raise ValueError("AlphaFold model does not match its protein:\n"
                         + af2[af2.identity < 0.95].to_string(index=False))
    # Experimental entries may be domain fragments (missing residues split the
    # polypeptide), so coverage is reported rather than required.
    partial = man[(man.kind == "pdb") & (man.identity < 0.95)]
    if len(partial):
        print(f"[structures] experimental entries covering <95% of the "
              f"sequence: {len(partial)} "
              f"({partial.identity.min():.2f}-{partial.identity.max():.2f})")
    DERIVED.mkdir(parents=True, exist_ok=True)
    man.to_csv(DERIVED / "structure_manifest.csv", index=False)

    # ---- the 51-protein structure subset -----------------------------------
    wide = man.pivot(index="global_idx", columns="kind", values="file")
    wide = wide.reindex(a.global_idx.to_numpy()).reset_index(drop=True)
    for kind in ("af2", "pdb"):
        col = f"{kind}_file"
        if col not in wide:
            wide[col] = pd.NA
    sub = pd.DataFrame({"global_idx": a.global_idx.to_numpy(),
                        "sequence": [seq_of[i] for i in a.global_idx],
                        "exp_pI": [pI_of[i] for i in a.global_idx],
                        "track": a.track.to_numpy(),
                        "seq_no": a.seq_no.to_numpy(),
                        "legacy_idx": a.legacy_idx.to_numpy()})
    sub = pd.concat([sub, wide[["af2_file", "pdb_file"]]], axis=1)
    sub.to_csv(DERIVED / "pidb_test_structure51.csv", index=False)
    print(f"[structures] wrote structure_manifest.csv ({len(man)} rows) and "
          f"pidb_test_structure51.csv (n={len(sub)})")


if __name__ == "__main__":
    main()
