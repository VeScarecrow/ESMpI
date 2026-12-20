# -*- coding: utf-8 -*-
"""GBMS: a nine-parameter pKa scale fitted to measured isoelectric points.

Quick start::

    import gbms

    counts = gbms.count_ionizable(sequences)
    pka, rmse = gbms.fit_scale(counts, measured_pi)      # 13-start fit
    predicted = gbms.solve_pi(pka, counts)               # charge balance

``gbms.SCALES`` holds 18 published scales for comparison, and
``gbms.bootstrap_scale`` quantifies the uncertainty of a fitted scale.
"""
from .bootstrap import (bootstrap_scale, exchange_scale, summarize_bootstrap,
                        summarize_exchange)
from .fit import default_starts, fit_scale, latin_hypercube
from .scale import (ACID_IDX, BASIC_IDX, DIMS, PKA_IPC1, PKA_IPC2, SCALE_ORDER,
                    SCALES, count_ionizable, normalize_sequence, promost_pi,
                    scale_slug, solve_pi, solve_pi_model, solve_pi_reference,
                    solve_pi_with_gradient)

__version__ = "1.0.0"

__all__ = [
    "DIMS", "SCALES", "SCALE_ORDER", "PKA_IPC1", "PKA_IPC2",
    "ACID_IDX", "BASIC_IDX",
    "normalize_sequence", "count_ionizable", "solve_pi",
    "solve_pi_model", "solve_pi_with_gradient", "solve_pi_reference",
    "promost_pi", "scale_slug",
    "fit_scale", "default_starts", "latin_hypercube",
    "bootstrap_scale", "summarize_bootstrap",
    "exchange_scale", "summarize_exchange",
]
