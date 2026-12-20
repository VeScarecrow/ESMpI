# -*- coding: utf-8 -*-
"""Inputs of the pIDB split: the all-versus-all identity table.

Input   data/derived/dataset.csv
Output  data/derived/homology_pairs_id20.csv    rebuilt identity table
        data/derived/homology_split.fasta       FASTA for the MMseqs2 command

``scripts/split_dataset.py`` reads two frozen snapshots from
``data/external/homology``: the MMseqs2 clusters at 30% identity and the
all-versus-all identity table truncated at 20%.  This stage rebuilds the
identity table and reports how far the rebuild is from the snapshot, so a
reader can check that the shipped input is machine-generated rather than hand
edited.  The clustering itself needs MMseqs2; the exact command is recorded in
``data/external/SOURCES.md`` and the FASTA it consumes is written here.

Identity is matches / alignment columns of a global BLOSUM62 alignment
(gap -10/-1, see :mod:`esmpi.homology`); the scan is exhaustive over the
2.7 M unordered pairs and takes about 15 min on six cores.

Usage   python -m scripts.homology_pairs [--limit N]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmpi.dataset import DERIVED, EXTERNAL, load_master  # noqa: E402
from esmpi.homology import GAP_EXTEND, GAP_OPEN  # noqa: E402

try:
    import parasail
except ImportError as exc:                       # pragma: no cover
    raise SystemExit("scripts.homology_pairs needs parasail "
                     "(pip install parasail)") from exc

CUTOFF = 0.20
JOBS = int(os.environ.get("PAIRS_JOBS", os.cpu_count() or 4))

_seqs: list[str] = []


def _init(seqs: list[str]) -> None:
    global _seqs
    _seqs = seqs


def _scan_one(args):
    i, sequence = args
    rows = []
    for j in range(i + 1, len(_seqs)):
        res = parasail.nw_stats_striped_16(sequence, _seqs[j], -GAP_OPEN,
                                           -GAP_EXTEND, parasail.blosum62)
        value = res.matches / res.length if res.length else 0.0
        if value >= CUTOFF:
            rows.append((i, j, round(value, 5)))
    return rows


def write_fasta(df: pd.DataFrame) -> Path:
    """FASTA consumed by the MMseqs2 command of SOURCES.md."""
    path = DERIVED / "homology_split.fasta"
    with open(path, "w", encoding="ascii") as fh:
        for g, s in zip(df.global_idx, df.sequence):
            fh.write(f">g{g}\n{s}\n")
    return path


def report(rebuilt: pd.DataFrame) -> None:
    frozen = pd.read_csv(EXTERNAL / "homology" / "nw_allpairs_id20.csv")
    both = rebuilt.merge(frozen, on=["i", "j"], suffixes=("_new", "_frozen"))
    print(f"[pairs] rebuilt {len(rebuilt)} pairs, snapshot {len(frozen)} pairs, "
          f"common {len(both)}")
    if len(both):
        d = (both.identity_new - both.identity_frozen).abs()
        print(f"[pairs] |identity difference| median {d.median():.4f}, "
              f"max {d.max():.4f}")
    high = rebuilt[rebuilt.identity >= 0.30]
    print(f"[pairs] pairs at or above 30% identity: {len(high)} "
          f"(the edges the split purges on)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0,
                    help="scan only the first N proteins (quick check)")
    args = ap.parse_args()

    df = load_master()
    fasta = write_fasta(df)
    print(f"[pairs] wrote {fasta} ({len(df)} sequences)")

    seqs = df.sequence.tolist()
    if args.limit:
        seqs = seqs[:args.limit]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=JOBS, initializer=_init,
                             initargs=(seqs,)) as ex:
        chunks = list(ex.map(_scan_one, list(enumerate(seqs)), chunksize=4))
    rebuilt = pd.DataFrame([r for chunk in chunks for r in chunk],
                           columns=["i", "j", "identity"])
    rebuilt.to_csv(DERIVED / "homology_pairs_id20.csv", index=False)
    print(f"[pairs] scanned {len(seqs)} proteins in {time.time() - t0:.0f}s")
    report(rebuilt)


if __name__ == "__main__":
    main()
