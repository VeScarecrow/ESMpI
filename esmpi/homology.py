# -*- coding: utf-8 -*-
"""Sequence identity between proteins (global Needleman-Wunsch, BLOSUM62).

One definition is used everywhere in this repository::

    global alignment, BLOSUM62, gap open -10, gap extend -1, and
    identity = identical residues / alignment columns

Gaps count towards the denominator, so a fragment cannot look like a full
match to its parent protein.  The frozen table
``data/external/homology/nw_allpairs_id20.csv`` uses the other common
caliber (matches / shorter sequence) because it was produced by an earlier
scan; the split builder consumes it as-is, and the homology summaries are
recomputed with this module, which is why the two can disagree for the same
pair.

Two implementation details matter:

* the score screen is vectorised over the reference pool and only the best
  ``TOPK`` candidates are aligned in full, which keeps a 2.5 million pair scan
  in the minutes range;
* every identity is computed with a **fresh** aligner.  Biopython's alignment
  iterator caches backtracking state, so reusing one aligner across pairs
  makes the chosen co-optimal alignment (and hence the identity) drift; the
  guard band re-enumerates the co-optimal alignments of the winner and reports
  the maximum, which is the conservative value for a leakage claim.
"""
from __future__ import annotations

import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices

try:                                     # fast screen, identical scoring model
    import parasail
except ImportError:                      # pragma: no cover - optional speedup
    parasail = None

BLOSUM62 = substitution_matrices.load("BLOSUM62")
GAP_OPEN, GAP_EXTEND = -10, -1       # ints: parasail's ctypes interface demands them

TOPK = 64          # candidates aligned in full per query
GUARD_CAP = 300    # co-optimal alignments enumerated for the winner
GUARD_BAND = 0.012  # observed spread between co-optimal identities


def new_aligner() -> PairwiseAligner:
    a = PairwiseAligner()
    a.mode = "global"
    a.substitution_matrix = BLOSUM62
    a.open_gap_score = GAP_OPEN
    a.extend_gap_score = GAP_EXTEND
    return a


def identity(aln) -> float:
    """Identical residues divided by alignment columns (gaps in the columns)."""
    x, y = aln[0], aln[1]
    matches = sum(1 for p, q in zip(x, y) if p == q and p != "-")
    return matches / len(x) if len(x) else 0.0


def score(query: str, target: str) -> int:
    """Optimal global alignment score (same objective for either backend)."""
    if parasail is not None:
        return parasail.nw_striped_16(query, target, -GAP_OPEN, -GAP_EXTEND,
                                      parasail.blosum62).score
    return new_aligner().score(query, target)


def score_pool(query: str, pool) -> np.ndarray:
    """Scores against every reference sequence (the screening step)."""
    if parasail is not None:
        return np.array([parasail.nw_striped_16(
            query, s, -GAP_OPEN, -GAP_EXTEND, parasail.blosum62).score
            for s in pool], dtype=np.int32)
    aligner = new_aligner()          # scoring is stateless, reuse is safe here
    return np.array([aligner.score(query, s) for s in pool], dtype=np.int32)


def best_match(query: str, pool, topk: int = TOPK) -> dict:
    """Best reference partner of ``query`` by global identity.

    Returns the identity of the winning pair, the maximum over its co-optimal
    alignments (``guard``) and the partner position in ``pool``.
    """
    scores = score_pool(query, pool)
    k = min(topk, len(scores))
    shortlist = np.argpartition(scores, -k)[-k:]

    cands = []
    for i in shortlist:
        value = identity(new_aligner().align(query, pool[i])[0])
        cands.append((value, int(i)))
    value, partner = max(cands)

    guard = value
    if GUARD_BAND >= 0.0:            # conservative bound on co-optimal choices
        for n, aln in enumerate(new_aligner().align(query, pool[partner])):
            guard = max(guard, identity(aln))
            if n + 1 >= GUARD_CAP:
                break
    return {"identity": value, "guard": guard, "partner": partner}
