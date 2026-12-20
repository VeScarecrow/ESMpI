# Structure inputs of the experimental-structure subset

Two structure sets for the 51 held-out proteins with a usable experimental
structure (`results/tables/method_comparison_structure51.csv`). Files are named
`g<legacy_idx>.pdb`, where `legacy_idx` is the row index of the archived
structure pipeline, **not** the canonical `global_idx` of
`data/derived/dataset.csv`.

```
af2/   official AlphaFold DB model, one per protein            51/51
pdb/   experimental entry retained by the structure pipeline   51/51
```

## Crosswalk

`pipeline/build_structures.py` resolves `legacy_idx -> global_idx` through the
archived `(track, seq_no)` pair of `data/external/legacy/{split_legacy,
structure_subset}.csv` and asserts the result against the independent
crosswalk stored in `data/external/legacy/structure_af2_51_per_protein.csv`
(both the legacy and the canonical index sets must agree). The same run
extracts the modelled chain, compares it with the reference sequence by
global alignment, and writes:

```
data/derived/structure_manifest.csv   one row per file: chain, residues,
                                      sequence identity, relative path
data/derived/pidb_test_structure51.csv    the 51 proteins with their structures
```

## AlphaFold models

Official AFDB entries (`AF-<accession>-F1-model_v4`), one model per protein,
single chain, downloaded when the structure branch was run. All 51 models
cover the full sequence (identity 100% after alignment); they are the input of
`results/tables/structure_af2_51.csv`.

## Experimental entries

All 51 proteins have the PDB file the structure pipeline used. Seven of them
are domain fragments rather than complete chains (sequence identity to the
reference < 0.95), which `structure_manifest.csv` records:

```
legacy_idx: 815 (0.514) 153 (0.678) 811 (0.695) 1327 (0.792)
            891 (0.948) 2243 (0.426) 2291 (0.412)
```

The remaining 44 entries cover ≥ 95% of the reference sequence.

## Why no pI is recomputed here

PropKa, PypKa and DeepKa are external predictors that are not run by this
repository (they need their own environments and, for DeepKa, a trained
network). Their per-protein output for the 51 proteins is frozen under
`data/external/legacy/` and scored by `pipeline/structure_baselines.py`; what
this directory makes reproducible is the input side, i.e. which structure
belongs to which protein and how much of the sequence it covers.
