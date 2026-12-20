# -*- coding: utf-8 -*-
"""Learn the seven residue-type pooling weights by nested cross-validation.

The weights (one per ionizable residue type D/E/H/K/C/Y/R) are selected inside
a 10-fold outer / 5-fold inner nested-CV loop on the training partition only;
the held-out partition is scored once, after selection is complete.

Every (encoder, pKa scale) combination writes one summary CSV plus one per-fold
CSV under ``data/derived/nested_cv``; finished files are skipped, so the sweep
is resumable.  The reported ESMpI uses only the row
``esm2150m__GBMS_pIDB.csv`` (weights 0.015625/1/1/0.5/1/0.015625/4.0); the full
19 x 6 grid backs the encoder comparison.

Usage   python -m scripts.tune_weights --encoder ESM2-150M --jobs 8
        python -m scripts.tune_weights --pka "GBMS (pIDB)" --jobs 5
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from esmpi.nested_cv import run_cli  # noqa: E402


if __name__ == "__main__":
    run_cli("sklearn")
