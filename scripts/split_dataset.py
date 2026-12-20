# -*- coding: utf-8 -*-
"""Build the pIDB homology-controlled train/test split.

Input   data/derived/dataset.csv                      2324 proteins
        data/external/homology/mmseqs_clusters_30id.tsv  MMseqs2 clusters at 30% identity
        data/external/homology/nw_allpairs_id20.csv   all-vs-all Needleman-Wunsch identities >= 0.20
Output  data/derived/pidb_split.csv                   global_idx, part
        data/derived/pidb_train.csv                   training proteins, full columns (n=1928)
        data/derived/pidb_test.csv                    held-out proteins, full columns (n=396)

Protocol
--------
1. Union the MMseqs clusters at 30% identity into connected components.
2. Greedily assign components to test until the 25% target is reached
   (components sorted by size, ties broken by a seeded permutation).
3. Purify: any test component that shares a >=30% identity edge with a train
   component is moved to train. After this step no cross-set pair is >=30%,
   which yields pIDB-train (n=1928) and pIDB-test (n=396).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmpi.dataset import DERIVED, EXTERNAL, load_master  # noqa: E402

SEED = 20261012
FRAC = 0.25
THR = 0.30


def connected_components(n: int, pairs: pd.DataFrame, thr: float) -> np.ndarray:
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    sub = pairs[pairs["identity"] >= thr]
    for a, b in zip(sub["i"].to_numpy(int), sub["j"].to_numpy(int)):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.array([find(x) for x in range(n)])


def greedy_alloc(families, n_total: int, seed: int, frac: float):
    rng = np.random.default_rng(seed)
    sizes = np.array([len(f) for f in families])
    order = rng.permutation(len(families))
    ranked = sorted(range(len(families)), key=lambda k: (-sizes[k], order[k]))
    cap = frac * n_total
    test, train = [], []
    for k in ranked:
        (test if len(test) + len(families[k]) <= cap else train).extend(families[k])
    return np.array(sorted(train)), np.array(sorted(test))


def main() -> None:
    df = load_master()
    n = len(df)

    clu = pd.read_csv(EXTERNAL / "homology" / "mmseqs_clusters_30id.tsv", sep="\t",
                      header=None, names=["rep", "member"])
    # Keep the file order: the greedy allocator breaks size ties with a seeded
    # permutation indexed by family position, so order is part of the protocol.
    families = {}
    for rep, member in zip(clu["rep"], clu["member"]):
        families.setdefault(rep, []).append(int(member))
    families = list(families.values())
    pairs = pd.read_csv(EXTERNAL / "homology" / "nw_allpairs_id20.csv")
    roots = connected_components(n, pairs, THR)

    train, test = greedy_alloc(families, n, SEED, FRAC)
    train_roots = set(roots[train].tolist())
    kept_test = [t for t in test if roots[t] not in train_roots]
    train = np.array(sorted(train.tolist() + [t for t in test if roots[t] in train_roots]))
    test = np.array(sorted(kept_test))

    tr, te = set(train.tolist()), set(test.tolist())
    cross = int((((pairs["i"].isin(tr)) & (pairs["j"].isin(te))) |
                 ((pairs["j"].isin(tr)) & (pairs["i"].isin(te))))[
        pairs["identity"] >= THR].sum())
    assert cross == 0, f"{cross} cross-set pairs >= {THR:.2f}"

    part = np.array(["train"] * n, dtype=object)
    part[test] = "test"
    out = pd.DataFrame({"global_idx": np.arange(n), "part": part})
    out.to_csv(DERIVED / "pidb_split.csv", index=False)

    # Self-contained train/test tables with the full master-table columns so
    # that a reader does not have to join pidb_split.csv with dataset.csv.
    df["part"] = part
    df[df["part"] == "train"].drop(columns=["part"]).to_csv(
        DERIVED / "pidb_train.csv", index=False)
    df[df["part"] == "test"].drop(columns=["part"]).to_csv(
        DERIVED / "pidb_test.csv", index=False)

    print(f"[split] pIDB seed={SEED}: train={len(train)} test={len(test)} cross>={THR}={cross}")
    print(f"     source in test: {df.iloc[test].source.value_counts().to_dict()}")
    print(f"     pI median train/test: {df.iloc[train].exp_pI.median():.2f} / "
          f"{df.iloc[test].exp_pI.median():.2f}")


if __name__ == "__main__":
    main()
