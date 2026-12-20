# -*- coding: utf-8 -*-
"""Maximum sequence identity of every evaluation protein to a reference pool.

Input   data/derived/dataset.csv, data/derived/pidb_split.csv
Output  data/derived/homology_max_identity.csv

Three comparisons, each with the global-identity protocol of
:mod:`esmpi.homology` (BLOSUM62, gap -10/-1, matches over alignment columns):

  ipc25_to_ipc75      IPC_protein_25 (581)  vs IPC_protein_75 (1743)
  pidb_test_to_train  pIDB-test      (396)  vs pIDB-train     (1928)
  pidb_test_to_ipc75  pIDB-test      (396)  vs IPC_protein_75 (1743)

The scan is exhaustive over pairs (~2.5 M alignments), with the score screen
and the guard band vectorised on parasail.  Throughput is roughly 650 pairs per
second per four cores, so the three comparisons take about an hour; it is a
full Needleman-Wunsch, no heuristic filter.  ``scripts/homology_tables.py``
only bins this table, so the binned tables can be re-derived without re-running
the alignment.

Output columns: comparison, global_idx, max_identity, guard_identity,
partner_global_idx.  ``guard_identity`` is the maximum over the co-optimal
alignments of the winning pair and is never below ``max_identity``.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmpi.dataset import DERIVED, load_master, load_split  # noqa: E402
from esmpi.homology import best_match  # noqa: E402

JOBS = int(os.environ.get("HOMOLOGY_JOBS", 4))

_pool: list[str] = []


def _init(pool: list[str]) -> None:
    global _pool
    _pool = pool


def _scan_one(args):
    global_idx, sequence = args
    best = best_match(sequence, _pool)
    return (global_idx, best["identity"], best["guard"], best["partner"])


def comparisons(df: pd.DataFrame):
    """(label, query indices, reference indices) for the three comparisons."""
    split = load_split("pidb").reindex(df.global_idx).to_numpy()
    ipc25 = df.global_idx[df.orig_part == "test581"].to_numpy()
    ipc75 = df.global_idx[df.orig_part == "train75"].to_numpy()
    pidb_test = df.global_idx[split == "test"].to_numpy()
    pidb_train = df.global_idx[split == "train"].to_numpy()
    assert (len(ipc25), len(ipc75), len(pidb_test), len(pidb_train)) == \
        (581, 1743, 396, 1928), "unexpected split sizes"
    return [("ipc25_to_ipc75", ipc25, ipc75),
            ("pidb_test_to_train", pidb_test, pidb_train),
            ("pidb_test_to_ipc75", pidb_test, ipc75)]


def main() -> None:
    df = load_master().set_index("global_idx")
    rows = []
    for label, query_idx, ref_idx in comparisons(df.reset_index()):
        pool = df.loc[ref_idx, "sequence"].tolist()
        queries = list(zip(query_idx, df.loc[query_idx, "sequence"]))
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=JOBS, initializer=_init,
                                 initargs=(pool,)) as ex:
            hits = list(ex.map(_scan_one, queries, chunksize=8))
        out = pd.DataFrame(hits, columns=["global_idx", "max_identity",
                                          "guard_identity", "partner"])
        out.insert(0, "comparison", label)
        out["partner_global_idx"] = ref_idx[out.pop("partner").to_numpy()]
        rows.append(out)
        print(f"[homology-scan] {label}: {len(query_idx)} x {len(ref_idx)} "
              f"pairs in {time.time() - t0:.0f}s, "
              f"max identity {out.max_identity.max():.4f}")

    table = pd.concat(rows, ignore_index=True)
    table.to_csv(DERIVED / "homology_max_identity.csv", index=False)
    print(f"[homology-scan] wrote {len(table)} rows to "
          f"{DERIVED / 'homology_max_identity.csv'}")


if __name__ == "__main__":
    main()
