# ESMpI

Isoelectric point (pI) prediction from protein sequence.

ESMpI pairs a physical baseline with a small learned correction. The baseline
is the Henderson–Hasselbalch charge balance with nine pKa values fitted to
measured pI (the **GBMS** scale); the correction is an RBF-SVR on ESM-2 150M
embeddings of the seven ionizable residue types. Sequence only — no structure,
no alignment, no GPU needed at prediction time.

Held-out accuracy on 396 proteins with no cross-split pair above 30% sequence
identity (`results/tables/method_comparison.csv`):

| method | RMSE | note |
|---|---|---|
| **ESMpI** | **0.816** | GBMS baseline + ESM-2 residual |
| IPC (Kozlowski 2016) | 0.826 | nine textbook pKa values |
| IPC2 (2021) | 0.845 | IPC2 protein scale |
| GBMS | 0.850 | nine pKa values fitted here |
| IPC2.svr.19 | 0.856 | retrained on 19 literature pI values |
| KaML-ESM2 | 0.869 | archived prediction |
| pKALM | 0.879 | archived, retrained on the same training block |
| DeepKa | 0.965 | structure-based |
| PypKa | 1.029 | structure-based |
| PropKa | 1.034 | structure-based |

## Install

```bash
conda create -n esmpi python=3.11 -y
conda activate esmpi
pip install -r requirements.txt     # numpy pandas scipy scikit-learn matplotlib joblib biopython
```

Any Python ≥ 3.10 environment works (with or without conda); CPU is enough.
Optional extras: `parasail` for the fast identity
scan below, `torch` + `transformers` to embed sequences outside the bundled
dataset, and `onnxruntime` + `fastapi` for the server.

## Predict pI

```bash
python predict.py MEQTFVAIKPDGVQRGLCGEVMKFIQPMKHYLDLKDMPFYAGLCKYMSSGPVFAMVWEGEGIVKMMLGETNPADSKPGSIRGDFCINIGRNIIHGSDTVENAKMEVGLWFKPEEFVAYAEKAKAWVYE
python predict.py --fasta proteins.fa --out predictions.csv
python -m esmpi check              # recompute the held-out score (0.8160)
```

or from Python:

```python
from esmpi import ESMpI

model = ESMpI.load()                       # refits the residual SVR, ~15 s
frame = model.predict_frame(sequences)     # IPC_pI, GBMS_pI, ESMpI_pI
model.test_metrics()                       # {'RMSE': 0.816, ...}
```

`ESMpI.load()` is a refit rather than a file read: every call reloads the
frozen per-type embeddings and retrains the residual SVR, which takes about
15 s and needs no torch. The returned model is the object to reuse — after it
is loaded, predicting a bundled protein costs milliseconds.

That example protein is one of the 2,324 bundled proteins, so its prediction
(5.16 against a measured 5.07) is exact and offline. A sequence outside the
dataset is embedded on the fly when `torch` + `transformers` are installed;
without them the command still returns the IPC and GBMS baselines and says so.

## GBMS: fitting the nine pKa values

`gbms/` is a standalone package — no ESM, no dataset, no repo layout assumed.

```python
import gbms

counts = gbms.count_ionizable(sequences)      # (n, 9) ionizable-group counts
pka, rmse = gbms.fit_scale(counts, measured)  # 13-start least squares
predicted = gbms.solve_pi(pka, counts)        # charge balance -> pI

boot = gbms.bootstrap_scale(counts, measured, n_boot=200)
gbms.summarize_bootstrap(boot["samples"])
```

or from the shell, on any CSV with a sequence and a pI column:

```bash
python -m gbms fit --csv proteins.csv --out my_scale.json
python -m gbms bootstrap --csv proteins.csv --n-boot 1000 --out-dir boot/
```

What the fit does: minimise `RMSE(pI_HH(pKa), pI_measured)` over the nine
values with `scipy.optimize.least_squares` (trust-region reflective) and the
analytic gradient of the bisection, from 13 starting points (Thurlkill, IPC,
IPC2, and ten Latin-hypercube draws), box `[0, 14]`, no regularization. The
winner is the start with the lowest residual. Fitted on the training partition;
the nine values are `results/tables/pka_scale.csv`:

| Asp | Glu | His | Lys | Cys | Tyr | Arg | N-ter | C-ter |
|---|---|---|---|---|---|---|---|---|
| 3.86 | 4.49 | 5.50 | 9.25 | 7.87 | 12.84 | 10.52 | 5.74 | 5.74 |

That table holds the pKa values only. The RMSE of the fit on the training
partition is 0.8334 (`train_rmse` in `data/derived/pka_gbms.json`); the 0.850
in the comparison table at the top is the held-out RMSE of this scale as a pI
predictor (`results/tables/esmpi_metrics.csv`, row `GBMS`), not the fitting
error.

## ESMpI: learning the residual

```
pI = pI_HH(pKa_GBMS, counts)  +  SVR( pooled ESM-2 150M embeddings )
```

For each protein we keep the mean ESM-2 150M embedding of the residues of each
ionizable type — seven vectors plus their counts. Pooling them with the weights
below gives one 640-d vector, and an RBF-SVR maps it to the residual
`pI_measured − pI_HH`, trained with the sample weights
`1 + max(|pI_measured| − 9, 0)`: every protein is counted once up to pI 9, and
the alkaline tail is up-weighted linearly, which is where the physical
baseline is weakest (`esmpi/model.py`, `sample_weight`).

| D | E | H | K | C | Y | R |
|---|---|---|---|---|---|---|
| 0.0156 | 1 | 1 | 0.5 | 1 | 0.0156 | 4 |

The weights come from a 10-fold outer / 5-fold inner nested search that only
ever sees the training partition (`esmpi/nested_cv.py`,
`results/tables/encoder_grid.csv`). The correction is not a composition effect:
shuffling the internal residues while keeping composition, length and termini
pushes the RMSE back to the physics level
(`data/derived/shuffle_control/`).

## Repository layout

```
gbms/                nine-pKa fit: charge balance, least squares, bootstrap
  scale.py           pKa constants, Henderson-Hasselbalch solvers
  fit.py             multi-start fit
  bootstrap.py       bootstrap and data-exchange resampling
esmpi/               the model
  dataset.py         master table, splits, on-disk paths
  features.py        20 pI columns (19 literature + GBMS) + 129 descriptors
  embeddings.py      per-residue-type ESM embeddings and pooling
  model.py           SVR estimators, out-of-fold helpers, metrics
  nested_cv.py       pooling-weight search
  homology.py        sequence identity (Needleman-Wunsch)
  predict.py         ESMpI.load() / predict() / predict_frame()
  bundle.py          saved model bundles
scripts/             one script per task (see `python run_all.py --list`)
data/                raw release, frozen external inputs, derived tables
results/             tables and figures the scripts write
Benchmark/           self-contained reproduction example (data + expected output)
server/              FastAPI + ONNX service (Podman image)
run_all.py           step runner
predict.py           command-line predictor
```

## Reproduce the paper numbers

```bash
python Benchmark/run_benchmark.py
```

One self-contained command, no GPU and no torch: it refits ESMpI on the bundled
training partition, predicts the 396 held-out proteins, and checks the result
against the reference we shipped. You should get RMSE **0.8160** on the 396 and
**0.6111** on the 51-protein structure subset. See [Benchmark/](Benchmark/) for
the input data and the expected output.

## Reproduce everything

```bash
python run_all.py                # about an hour on four cores, no torch, no network
python -m esmpi check            # asserts the held-out RMSE is 0.8160
```

The identity scan is most of that hour (three exhaustive comparisons at about
650 pairs/s on four cores); every other step is minutes. That throughput needs
`parasail`, which `requirements.txt` keeps optional: without it
`esmpi/homology.py` falls back to a pure-Biopython alignment that is about
three to four times slower per pair, so the same chain takes several hours
instead of one.

`run_all.py` runs, in order: `data → split → gbms → features → train →
compare → structures → structure-scores → gain → homology → grid → export →
shuffle-control → figures`. Every step asserts what it produced: provenance of
the raw inputs, the identity purity of the split, the fitted pKa values, the
archived third-party joins, and the RMSE of each reported table.

Long or GPU-bound steps are separate:

```bash
python run_all.py weights        # nested-CV pooling weights (hours-days, CPU or cuML)
python run_all.py bootstrap      # pKa bootstrap / data exchange (hours)
python run_all.py pairs          # rebuild the all-pairs identity table (an hour)
python run_all.py shuffle-embed  # ESM embeddings of shuffled sequences (torch)
python run_all.py pkalm          # pKALM retrained on the training block (torch)
python run_all.py runtime        # runtime benchmark (needs exported ONNX assets)
```

## Where the numbers live

| file | content |
|---|---|
| `results/tables/esmpi_metrics.csv` | IPC, IPC2, GBMS, ESMpI, IPC2.svr.19 on the held-out partition |
| `results/tables/method_comparison.csv` | the same plus archived third-party tools |
| `results/tables/method_comparison_structure51.csv` | subset with experimental structures |
| `results/tables/pka_scale.csv` | fitted pKa values next to IPC and IPC2 |
| `results/tables/pooling_weights.csv` | the seven pooling weights |
| `results/tables/encoder_grid.csv` | 114 encoder × pKa-scale combinations from the weight search |
| `results/tables/scale_gain.csv` | physics-only vs physics+ESM for 19 scales |
| `results/tables/homology_*.csv` | identity-to-training-pool distributions |
| `results/tables/structure_*.csv` | structure-based predictors (frozen inputs) |
| `results/tables/per_protein_test.csv` | per-protein predictions on the held-out set |
| `data/derived/pka_gbms.json` | the fitted scale, machine-readable |
| `data/derived/external_methods.csv` | archived predictions aligned to the master table |
| `data/derived/models/esm2150m__GBMS_pIDB.joblib` | fitted model bundle |

## The train/test split

The official IPC 75/25 partition overlaps: 55% of `IPC_protein_25` shares ≥30%
sequence identity with a training protein, which flatters any model evaluated
on it. `scripts/split_dataset.py` instead builds **pIDB**: MMseqs2 clusters at
30% identity are merged into connected components, components are assigned to
the test side up to a 25% target, and any test component with a ≥30% edge to a
training component is moved back. The result is 1,928 / 396 with no cross-split
pair at or above 30% (asserted). `results/tables/homology_*.csv` shows the
before-and-after.

The split ships as three files under `data/derived/`:

| file | rows | columns |
|---|---|---|
| `pidb_split.csv` | 2,324 | `global_idx, part` (compact partition map) |
| `pidb_train.csv` | 1,928 | full master-table columns: `global_idx, sequence, sequence_raw, exp_pI, orig_part, source, length` |
| `pidb_test.csv` | 396 | same columns, the held-out set |

`pidb_train.csv` and `pidb_test.csv` are self-contained — open either one and
you have the sequences and measured pI directly.

## Data

- `data/raw/` — the published IPC2 release files, SHA-256 pinned in
  `data/raw/SOURCES.md`.
- `data/external/` — frozen inputs: per-type ESM-2 150M embeddings for all
  2,324 proteins (`pertype_esm2150m.npz`, plus five other encoders), the
  homology tables, archived third-party predictions, bootstrap resamples.
  Web services cannot be re-run offline, so their outputs are shipped and only
  re-scored; each file is anchored to the master table by exact sequence match
  and asserted in `scripts/compare_methods.py`.
- `data/structures/` — AlphaFold models and experimental entries for the
  51-protein subset, named by the legacy row index (`data/structures/SOURCES.md`).
- `data/derived/` — everything the scripts regenerate, including the
  self-contained `pidb_train.csv` / `pidb_test.csv` and the 51-protein
  experimental-structure subset `pidb_test_structure51.csv`.

## Server

```bash
cd server
podman build -t esmpi-server:latest .
podman run --rm -p 8000:8000 esmpi-server:latest
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"id":"lysozyme","sequence":"KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"}'
```

ONNX ESM-2 150M + numpy SVR + self-contained physics, no torch and no sklearn
at runtime. See [server/README.md](server/README.md) for the fp32/int8
backends and the 396-protein verification.

## Citation

If you use ESMpI, the bundled data, or this benchmark in your work, please cite
the preprint:

> Fangfang Luo, Xiangxiang Lu, Zhitao Cai, Hongyu Lin, Yandong Huang.
> Protein language model-boosted prediction of isoelectric point.
> *ChemRxiv*, 2026. DOI: [10.26434/chemrxiv.15009857](https://doi.org/10.26434/chemrxiv.15009857)
> (preprint, 5 October 2026).

## License

MIT — see [LICENSE](LICENSE). Third-party components and data sources keep their
own terms; see [NOTICE](NOTICE).
