#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the pipeline, one named step per task.

    python run_all.py                    # every CPU step, about an hour
    python run_all.py gbms train figures # only these steps
    python run_all.py --list             # what the steps are

Default chain
  data              raw IPC2 release -> master table (2,324 proteins)
  split             homology-controlled train/test partition (1,928 / 396)
  gbms              fit the nine pKa values on the training partition
  features          149-descriptor table (input of the IPC2.svr.19 baseline)
  train             ESMpI + baselines on the held-out partition
  compare           score archived third-party predictions
  structures        check the structure inputs of the 51-protein subset
  structure-scores  score the structure-based predictors
  gain              ESM gain over each pKa scale
  homology          identity scan + binned identity tables
  grid              merge the nested-CV weight search
  export            save the model bundle (server and runtime benchmark)
  shuffle-control   pI prediction for shuffled sequences
  figures           all figures

Long or torch-dependent steps are never part of the default chain:
  pairs             rebuild the all-pairs identity table behind the split (~15 min)
  weights           nested-CV search for the seven pooling weights (hours-days)
  pkalm             pKALM retrained on the training partition (torch)
  bootstrap         pKa bootstrap and data-exchange resampling (hours)
  shuffle-embed     ESM embedding of shuffled sequences (torch)
  runtime           runtime benchmark (needs the exported ONNX assets)
"""
from __future__ import annotations

import subprocess
import sys

STEPS = {
    "data": ["scripts.build_dataset"],
    "split": ["scripts.split_dataset"],
    "gbms": ["scripts.fit_pka_scale"],
    "features": ["scripts.build_features"],
    "train": ["scripts.train_esmpi"],
    "compare": ["scripts.compare_methods"],
    "structures": ["scripts.structure_inventory"],
    "structure-scores": ["scripts.structure_tables"],
    "gain": ["scripts.scale_gain"],
    "homology": ["scripts.homology_scan", "scripts.homology_tables"],
    "grid": ["scripts.summarize_weights"],
    "export": ["scripts.export_models"],
    "shuffle-control": ["scripts.evaluate_shuffle"],
    "figures": ["scripts.make_figures"],
    "pairs": ["scripts.homology_pairs"],
    "weights": ["scripts.tune_weights"],
    "pkalm": ["scripts.pkalm_retrain"],
    "bootstrap": ["scripts.bootstrap_pka"],
    "shuffle-embed": ["scripts.shuffle_sequences"],
    "runtime": ["scripts.benchmark_runtime"],
}

DEFAULT_CHAIN = ["data", "split", "gbms", "features", "train", "compare",
                 "structures", "structure-scores", "gain", "homology", "grid",
                 "export", "shuffle-control", "figures"]


def main(argv) -> int:
    requested = argv[1:]
    if requested == ["--list"]:
        for name in DEFAULT_CHAIN + [s for s in STEPS if s not in DEFAULT_CHAIN]:
            print(f"{name:<16} {', '.join(STEPS[name])}")
        return 0
    steps = requested or DEFAULT_CHAIN
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise SystemExit(f"unknown step(s): {unknown}\n"
                         f"available: {sorted(STEPS)}")

    for step in steps:
        for module in STEPS[step]:
            print(f"\n=== {step}: {module} " + "=" * 48, flush=True)
            code = subprocess.call([sys.executable, "-m", module])
            if code != 0:
                raise SystemExit(f"step '{step}' failed in {module} (exit {code})")
    print("\n[done] all requested steps completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
