# -*- coding: utf-8 -*-
"""Per-residue-type ESM embeddings and the pooling that feeds the SVR.

For every protein and each of the seven ionizable residue types (D, E, H, K,
C, Y, R) we keep the mean ESM embedding of the residues of that type: an
array of shape ``(n_proteins, 7, hidden_size)`` plus the per-type counts.  The
mean is taken over single residues, so a protein of any length becomes exactly
seven vectors; the SVR then sees a weighted average of those vectors.

``data/external/pertype_<encoder>.npz`` holds the frozen archives (see
``data/external/SOURCES.md``).  They are inputs, not cache: regenerating them
needs torch and the ESM weights, which this repository deliberately does not
require for the default pipeline.
"""
from __future__ import annotations

import numpy as np

from .dataset import EXTERNAL

ION = "DEHKCYR"
ENCODERS = ["ESM2-35M", "ESM2-150M", "ESM2-650M",
            "ESMC-300M", "ESMC-600M", "ESM3-1.4B"]
DEFAULT_ENCODER = "ESM2-150M"

# Archives written by earlier extraction runs, still accepted for the two
# smallest ESM-2 models.
LEGACY_ARCHIVES = {
    "ESM2-35M": EXTERNAL / "esm2_pertype_35m.npz",
    "ESM2-150M": EXTERNAL / "esm2_pertype_150m.npz",
}


def slug(name: str) -> str:
    """File-name-safe encoder name: ``ESM2-150M`` -> ``esm2150m``."""
    return name.replace("-", "").replace(".", "p").lower()


def pool(pt, cn, weights) -> np.ndarray:
    """Weighted mean of the seven per-type vectors.

    ``pt`` is (n, 7, h), ``cn`` is (n, 7) and ``weights`` is (7,); residue
    types the protein lacks drop out, so the result is normalised by the
    weighted count actually present.
    """
    weighted = cn * np.asarray(weights, dtype=float)[None, :]
    return np.einsum("nk,nkh->nh", weighted, pt) / np.clip(
        weighted.sum(1, keepdims=True), 1e-9, None)


def load_pertype(name, sequences, sequence_index=None):
    """Frozen ``(pt, cn)`` for ``name``, aligned with ``sequences``.

    Raises if the archive does not cover the sequences; it never silently
    reorders rows.
    """
    sequences = list(sequences)
    if sequence_index is None:
        sequence_index = {seq: i for i, seq in enumerate(sequences)}
    archive = EXTERNAL / f"pertype_{slug(name)}.npz"
    if not archive.exists():
        legacy = LEGACY_ARCHIVES.get(name)
        if legacy is None or not legacy.exists():
            raise FileNotFoundError(f"no frozen per-type embeddings for {name}: {archive}")
        _convert_legacy(name, legacy, archive, sequences, sequence_index)

    with np.load(archive, allow_pickle=False) as data:
        pt = data["pt"].astype(np.float64)
        cn = data["cn"].astype(np.float64)
    if pt.shape[0] != len(sequences) or cn.shape != (len(sequences), len(ION)):
        raise ValueError(f"{archive}: array is not aligned with the sequences")
    if not np.isfinite(pt).all() or not np.isfinite(cn).all():
        raise ValueError(f"{archive}: non-finite embedding values")
    return pt, cn


def _convert_legacy(name, source, archive, sequences, sequence_index):
    """Write the canonical archive from an older, key-indexed extraction."""
    with np.load(source, allow_pickle=True) as data:
        keys = [str(k) for k in data["keys"]]
        pt = data["site_per_type"].astype(np.float32)
        cn = data["site_counts"].astype(np.float32)
    missing = [k for k in keys if k not in sequence_index]
    if missing:
        raise ValueError(f"{source}: {len(missing)} sequence(s) outside the dataset")
    row = np.array([sequence_index[k] for k in keys])
    out_pt = np.zeros((len(sequences), len(ION), pt.shape[2]), dtype=np.float32)
    out_cn = np.zeros((len(sequences), len(ION)), dtype=np.float32)
    out_pt[row] = pt
    out_cn[row] = cn
    np.savez_compressed(archive, pt=out_pt, cn=out_cn)
