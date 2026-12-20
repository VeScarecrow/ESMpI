# ESMpI Benchmark

A worked example: run ESMpI on the exact data the paper reports, and check
that you get the same numbers we did. No GPU, no `torch`, no network — the
model refits itself on the bundled training partition and predicts the test
proteins from their frozen ESM-2 embeddings.

## Run it

Prerequisites: **Python ≥ 3.10**, and a full clone of this repository
(including `data/`, which holds the frozen ESM-2 embeddings the model needs).
No GPU, no `torch`, no network access required.

1. Create an environment and install the dependencies (from the repository
   root; any Python ≥ 3.10 environment works, conda is just the suggested way):

   ```bash
   conda create -n esmpi python=3.11 -y
   conda activate esmpi
   pip install -r requirements.txt
   ```

2. Run the benchmark — either from the repository root:

   ```bash
   python Benchmark/run_benchmark.py
   ```

   or from inside this folder:

   ```bash
   cd Benchmark
   python run_benchmark.py
   ```

   Both work; the script resolves every path from its own location, so your
   current directory does not matter.

That is the whole thing. It takes about half a minute and prints:

```
[benchmark] data verified: 1928 train / 396 test / 51 structure subset, matching the bundled split
[benchmark] refitting ESMpI on the bundled training partition ...
[benchmark] predicting pI for 396 held-out proteins ...

     subset   n   RMSE    MAE     R2  outlier_rate
  pIDB-test 396 0.8160 0.5812 0.6290        0.4116
structure51  51 0.6111 0.4193 0.7723        0.2353

[benchmark] predictions_test.csv: max|difference vs expected| = 0.00e+00 (match)
[benchmark] metrics.csv:          max|difference vs expected| = 0.00e+00 (match)
```

If your RMSE is **0.8160** on the 396 held-out proteins and **0.6111** on the
51-protein structure subset, you have reproduced the paper. The script exits
with code `0` on a match and `1` on a mismatch, so you can also use it in CI.

## Troubleshooting

- **`ModuleNotFoundError: No module named 'esmpi'`** — run the script by its
  path as shown above (not by copying it elsewhere); it adds the repository
  root to `sys.path` itself.
- **`No module named 'numpy' / 'pandas' / 'sklearn'`** — step 1 was skipped;
  run `pip install -r requirements.txt`.
- **"a bundled input is missing"** — the clone is incomplete. Make sure
  `data/derived/` and `data/external/` are present (the embeddings file
  `data/external/pertype_esm2150m.npz` is large but required).
- **A `MISMATCH` flag** — `data/` was modified, or the reference in
  `expected/` is stale. Restore the shipped CSVs and re-run.

## What is here

```
Benchmark/
  data/
    pidb_train.csv              1928 training proteins (what ESMpI learns from)
    pidb_test.csv               396 held-out proteins (input)
    pidb_test_structure51.csv    the 51 with an experimental structure (input)
  run_benchmark.py              the one command above
  expected/                     our reference output, for you to compare against
    predictions_test.csv        per-protein pI for all 396
    metrics.csv                 the table printed above
  output/                       where your run writes the same two files
```

The input CSVs are self-contained: each row already carries the `sequence` and
the measured `exp_pI`, so you can open them and see the data directly. Columns:
`global_idx, sequence, sequence_raw, exp_pI, orig_part, source, length`.

`pidb_train.csv` is the 1,928-protein training partition — the data ESMpI is
fitted on. The script checks at start-up that all three shipped CSVs match the
bundled split exactly (and that train and test share no sequence), so these
files are genuinely the data behind the numbers, not a decorative copy.

## What the script does

1. Refits ESMpI on the bundled 1,928-protein training partition
   (`esmpi.ESMpI.load()`, deterministic, offline).
2. Predicts pI for the 396 test sequences in `data/pidb_test.csv`.
3. Writes `output/predictions_test.csv` (per-protein `IPC_pI`, `GBMS_pI`,
   `ESMpI_pI` next to the measured `exp_pI`) and `output/metrics.csv`.
4. Scores the 396 and, separately, the 51-protein structure subset
   (selected by `global_idx` from `data/pidb_test_structure51.csv`).
5. Compares your `output/` with our `expected/` and prints the largest
   absolute difference.

## Expected vs. your run

Re-fitting the SVR on a different BLAS build shifts predictions by well under
`1e-3`, so the script reports the difference and treats anything below `1e-3`
as a match rather than demanding bit-identical output. A genuine mismatch
(the `MISMATCH` flag) means something is wrong — check that `data/` is
untouched and that you installed `requirements.txt`.

## Predicting your own sequences

The benchmark only covers the bundled proteins. To predict pI for new
sequences, see the top-level `README.md` (`python predict.py --fasta ...`);
novel sequences additionally need `torch` + `transformers` to be embedded.
