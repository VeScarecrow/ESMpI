# Frozen inputs

Files in this directory are inputs to the pipeline. They are not regenerated on
every run; each one is pinned by a SHA-256 and its producing procedure is
described below.

## `homology/mmseqs_clusters_30id.tsv`

MMseqs2 cluster assignment of the 2324 sequences at 30% identity, one
`rep<TAB>member` pair per line, indices referring to `global_idx` in
`data/derived/dataset.csv`. The family **order is part of the protocol**: the
greedy allocator breaks size ties with a seeded permutation indexed by family
position.

```
mmseqs createdb all.fa allDB
mmseqs cluster allDB clu tmp \
    --cluster-mode 1 --min-seq-id 0.30 -c 0.80 --cov-mode 0 \
    -e 1e-3 --similarity-type 2 --threads 8
mmseqs createtsv allDB allDB clu mmseqs_clusters_30id.tsv
```

Re-clustering the sequences in a different order yields 1380 instead of 1378
families (MMseqs2 clustering is greedy), which changes the split. The archived
assignment is therefore the fixed point of the protocol.

SHA-256 `4df7c7c6539d51fd178bc9e0a4de036f49cc30781ef4f6ec53195395d67402c5`

## `homology/nw_allpairs_id20.csv`

All-versus-all Needleman-Wunsch identity over the 2324 sequences, restricted to
unique undirected pairs with identity >= 0.20 (`i < j`, columns `i,j,identity`).
Multiple alignments of the same pair are reduced to their maximum identity.
61,844 pairs.

This table defines the connected components used both to allocate families and
to verify that no cross-split pair reaches 30% identity.

SHA-256 `bccf28c0cdaec4048916093ff8b1386c51ee05147eafde58600abd59b07b5308`

## `esm2_pertype_150m.npz`

ESM-2 150M (`esm2_t30_150M_UR50D`) per-residue-type mean embeddings for all 2324
sequences in `global_idx` order.

- `site_per_type` (2324, 7, 640) float16 - mean embedding per residue type,
  type order D/E/H/K/C/Y/R
- `site_counts` (2324, 7) int - number of residues of each type
- `keys` (2324,) - normalized sequences, must equal `dataset.csv`
- `exp_pI` (2324,)

Extraction protocol: frozen encoder, `add_special_tokens=True`, BOS/EOS removed,
`last_hidden_state`, mean over residues of each type.

SHA-256 `17b02b745e41747ae8738b96e867385eaa2595f3896888b7ff22f20ec5464ba7`

## Canonical `pertype_*.npz` archives

All six arrays use `pt` and `cn` keys in master `global_idx` order, with residue
types D/E/H/K/C/Y/R. They are the only embedding inputs required by the nested
encoder grid; no machine-specific extraction directory is referenced by code.

- `pertype_esm235m.npz`: SHA-256 `821b9d1e3008efd2ab43197eb527656733188a1cfe51490f34d3059116f1580b`
- `pertype_esm2150m.npz`: SHA-256 `7396cea57924709e29abd598cff6bab2791bae54067b5b822c02257841496a7e`
- `pertype_esm2650m.npz`: SHA-256 `dc119d855ebc3d829d3219345d29a09475fa35c60d79c77259eca7f3b963bcb4`
- `pertype_esmc300m.npz`: SHA-256 `22c807864c9d96186ebc2a520ce627b6e69d852962564025a8cd7f8045e51cf3`
- `pertype_esmc600m.npz`: SHA-256 `33e1e197a9d4d64b500cec81e4d06ad53df0ba1aaf709cad6a6f21caad79b227`
- `pertype_esm31p4b.npz`: SHA-256 `978517570bb0e9e2165593a69fb687bba8c2da8afbc92634c0141ad76dd0e41d`

## Third-party predictions

Snapshots by necessity: the services are not reproducible offline, so their
outputs are frozen here and only re-used, never re-submitted.

### `legacy/split_legacy.csv`

Protein table of the previous pipeline: one row per protein with
`global_idx` (legacy numbering), `sequence`, `track` (`train75` / `test581`),
`seq_no`, `orig_part`, `exp_pI`, `source`, `uniprot`. It is the crosswalk that
translates the legacy `(track, seq_no)` identifiers into sequences;
`scripts/compare_methods.py` re-anchors everything on the sequence and
asserts that all 2324 experimental pI values agree before any archived
prediction is used. Its `orig_part` column also records the 75/25 partition
used by the archived IPC2.svr.19 reproduction
(`results/tables/ipc75_trained_methods.csv`); it assigns the same
1,743/581 sizes as the official release files but to a different membership,
so the pipeline never mixes the two partitions.

SHA-256 `86b00e63232267758b8a6b10449498117025ddadaa9b16530257117ec1d5eaa5`

### `legacy/merged2324_structure_methods.csv`

Structure-based pI for all 2324 proteins keyed by `(track, seq_no)`.
`M1_DeepKa_Thurl` and `M2_PropKa_Thurl` are DeepKa / PropKa predictions on the
available structure (experimental PDB when available, otherwise AlphaFold2),
with missing ionisable groups filled from the Thurlkill scale; `M0_THURL` is the
Thurlkill-scale calculation without structure input.

SHA-256 `54c6ba749bbe0cacaad630c55fe28b03c05c656b1f02cb3ae76c0544f1850d1c`

### `legacy/pkalm_per_protein.csv`

pKALM prediction for the 396 pIDB-test proteins, keyed by legacy `global_idx`.
Submitted to the pKALM web service; the protein language model was trained by
its authors on a pool that may overlap IPC_protein, so archived pKALM
predictions are treated as potentially leaky.

SHA-256 `9ad5b0ad2a726a26ddb6c87d2fdc6eba7084b509a3bf12571a3aca1596faa33b`

### `legacy/kaml_per_protein.csv`

KaML-ESM2 pI for the 396 pIDB-test proteins (`global_idx`, `exp_pI`,
`pI_KaML_ESM2`, `n_sites_pred`, `n_sites_fallback`, `source`). Per-residue
KaML pKa values were obtained from the public server for 392 proteins and from
the authors' command-line implementation for the other 4 (`source`); they were
converted to one pI per protein with the hybrid protocol used for DeepKa, i.e.
Thurlkill values for Arg and the termini. Rows were re-keyed from the legacy
`global_idx` to the canonical one by exact sequence match and the experimental
pI was asserted to agree, so the join cannot be silently wrong. Scoring the
whole file reproduces the KaML row of `results/tables/method_comparison.csv`
(RMSE 0.8690 on 396 proteins);
```scripts/compare_methods.py``` reuses the same file for
`results/tables/method_comparison_structure51.csv`.

SHA-256 `aff10d7d93d6a1f5b1455e8a394c9dfb9cbd67ffcd95811915fa588a5e4a726e`

### `legacy/structure_subset.csv`

The 51 experimental-structure proteins used by
`results/tables/method_comparison_structure51.csv` (`global_idx`, `track`, `seq_no`,
`struct_source`, `conf_class`, `use_struct`). Class A means an X-ray structure
at better than 3.0 A resolution with a complete chain and no gaps; the flag was
assigned by the previous structure pipeline and is archived here because the
structure branch is outside the scope of this repository. Only the membership
of the subset is frozen; every number in
`results/tables/method_comparison_structure51.csv` is recomputed from
`data/derived` and the predictions below. The matching structure files live in
`data/structures/` (see `data/structures/SOURCES.md`), named by this file's
legacy `global_idx`.

SHA-256 `82863d90fabc1112fc6ca571ad48ed1d5a6199d1e16f9578a262633f3edcb245`

Integrity note: a dozen legacy rows had their archived structure artifacts
attached to the wrong protein. Two of them (pI > 12) failed only because the
reference solver bracketed [2, 12]; `06_external_methods.py` now brackets
[0, 14]. Eleven rows are genuinely mislabelled — pairwise label swaps
(test581 164/476, 421/422, 277/506), a fragment filed under the wrong number
(111), and three rows built against a different sequence (123, 308, 1668) — and
are replaced by values remapped from the structure file that actually contains
their sequence. Two of them (test581 277 and 461) have no usable structure in
the snapshot and stay unavailable. All of these proteins lie outside the pIDB-test
set, so no reported number changes; the 51-protein subset is untouched.

### `legacy/structure_methods_corrections.csv`

Recomputed DeepKa / PropKa pI for the eleven rows above, keyed by
`(track, seq_no)` and by the canonical `global_idx`, with `status`
(`corrected` / `unavailable`) and the source structure for each row. Applied by
`scripts/compare_methods.py` after the archive join.

SHA-256 `f4949a8f7dbdec37a63f4e892ea521c6003cbde776fb99caa753de9e76f7ad53`

### `legacy/pkalm_retrained_per_protein.csv`

pKALM retrained on pIDB-train (reported in
`results/tables/method_comparison.csv`; the archived web-service model above
was trained on a pool that overlaps pIDB-test and is only comparable under the
IPC75 protocol of `results/tables/ipc75_trained_methods.csv`). Architecture and data protocol copied
from the official implementation; 5-fold CV on pIDB-train, fold-averaged
prediction. Regenerable with `python run_all.py pkalm` (torch);
re-running overwrites this snapshot. Test RMSE 0.8793 on pIDB-test.

### `legacy/structure_official_af2_per_protein.csv`

PropKa / PypKa / DeepKa pI for the 396 pIDB-test proteins computed on the
official AlphaFold DB structures (`canonical_idx`, `exp_pI`, `pI_PropKa`,
`pI_PypKa`, `pI_DeepKa`, per-method status columns). This is the structure block of
`results/tables/method_comparison.csv`; it replaces an earlier in-house AF2 prediction batch whose
structures deviated from the official release for a few difficult proteins.
Computed once through the respective services / tools and frozen here.

### `legacy/pypka_best_per_protein.csv`

Best-available PypKa pI for all 396 pIDB-test proteins (`canonical_idx`,
`track`, `pI_PypKa`, `pI_clean`, `pI_Thurlkill`, `exp_pI`). `track` records
the structure source: `exp_pdb` (experimental PDB entry), `fallback` (alternate
PDB entry when the primary one failed), `alphafold` (official AF2 model).
`pI_clean` is the curated column used by
`results/tables/method_comparison_structure51.csv`: experimental entries where
available plus the single-chain retry for the one protein whose primary PDB
file failed. The PypKa row (n=51) scores `pI_clean` on the 51-protein subset; re-computing its metrics reproduces the published RMSE 0.7287.

### `legacy/structure_hybrid_per_protein.csv`

Hybrid-protocol structure pI for two panels (`panel` = `AF2_396` or
`PDB_51`): PropKa / DeepKa / pypKa pI with the Cys/Tyr/Arg groups and both
termini taken from the Thurlkill scale (`pI_*_DEHK` columns) plus the pure
Thurlkill reference (`pI_Thurlkill`). The AF2 panel covers the 396 pIDB-test
proteins on official AF2 models (`results/tables/structure_af2_396.csv`); the
PDB panel covers the 51 experimental-structure proteins on experimental structures
(`results/tables/structure_pdb_51.csv`). Rows carry the
legacy row index (`legacy_idx`) and the sequence; both panels are re-anchored
to canonical indices by exact sequence match in
`scripts/structure_tables.py`, which also re-derives the published structure
metrics as a guard.

### `legacy/structure_af2_51_per_protein.csv`

Official-AF2 rerun for the 51 experimental-structure proteins on their AlphaFold models
(`canonical_idx`, `pI_PropKa`, `pI_pypKa`, `pI_DeepKa`, `pI_Thurlkill`) —
the `results/tables/structure_af2_51.csv` data. Kept separate from the AF2-396 file because its PropKa /
pypKa runs used the experimental-structure preparation, which differs slightly
from the batch run over all 396.

## `frozen_uncertainty/`

Per-resample pKa values for the two uncertainty experiments, produced by
`pipeline/pka_uncertainty.py`. They are frozen because the permutation run
costs hours; `scripts/make_figures.py` reads them directly, so the
`pka_bootstrap` and `pka_bootstrap_exchange` figures rebuild in seconds. Re-running the stage overwrites them.

| File | Content |
| --- | --- |
| `bootstrap_pka_pidb.csv` | 1000 x 9 bootstrap pKa vectors, pIDB-train, B=1000, single IPC2 start, seed 20240917 |
| `bootstrap_pka_pidb_summary.csv` | mean, sd, percentile CI, boundary pile-up per pKa |
| `bootstrap_pka_pidb_rmse.csv` | in-bag and out-of-bag RMSE per resample |
| `perm_pka_samples_pidb.csv` | 1000 x 9 pKa vectors, 396 train proteins swapped with the test set, 13 starts, seed 20260927 |
| `perm_pka_summary_pidb.csv` | mean, sd, percentile CI, median per pKa |

The archived values were produced with a 20-iteration Newton pI solver;
`gbms.scale.solve_pi` uses bisection, which differs by at most 0.007 pH, so a
recomputation is statistically identical but not bit-identical.

SHA-256 `2e88e8d0472cf959f8e66fc8de24d2d8a0dec6206328938f90114f74b2af67b2` (bootstrap samples)
SHA-256 `d27727cc00da2e8268f518e08e00ec64f2e529c768eec05b9679f41cf5e508a8` (bootstrap summary)
SHA-256 `e65d970df1dc60cf97266738930d61db2feebb79431ba737544cb074eb4dce90` (bootstrap RMSE)
SHA-256 `e42a12fd7e878a973ad2f1c4f89412f1aff95a54b29f7226ba74754d2da44675` (permutation samples)
SHA-256 `1c94f490d39924a1a877bb43ed465293a2d6cfdaa463ef88747e5d03329c2aec` (permutation summary)

