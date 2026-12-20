# -*- coding: utf-8 -*-
"""Extract ESM2-150M embeddings for composition-preserving sequence shuffles.

Only internal residues are permuted; sequence length, residue counts and the
N/C-terminal identities are unchanged.  The resulting archive is consumed by
``scripts.evaluate_shuffle``.  This optional extraction step requires PyTorch
and transformers; the downstream analysis itself does not.

Usage (an environment with torch + transformers)
  python -m scripts.shuffle_sequences

The frozen model is loaded from the local Hugging Face cache by default.  Before
extracting shuffled sequences, eight unmodified proteins are checked against the
frozen per-type archive to guard against tokenizer/model drift.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
EXTERNAL = ROOT / "data" / "external"

ION = "DEHKCYR"
MODEL = "facebook/esm2_t30_150M_UR50D"
SEED = 71923


def permute_internal(sequence, rng):
    if len(sequence) < 4:
        return sequence
    middle = list(sequence[1:-1])
    rng.shuffle(middle)
    return sequence[0] + "".join(middle) + sequence[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=10)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--output", type=Path,
                    default=DERIVED / "shuffle_control" / "sequence_shuffle_esm2150m.npz")
    args = ap.parse_args()
    if args.replicates < 1:
        raise ValueError("--replicates must be positive")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    # Force NumPy's scalar aliases to initialize before torch/model hooks; this
    # avoids a lazy numerictypes import conflict in the local torch environment.
    np.ones((2, 2)).mean(axis=0)
    import torch
    from transformers import AutoModel, AutoTokenizer

    with (DERIVED / "dataset.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: int(row["global_idx"]))
    with (DERIVED / "pidb_split.csv").open(encoding="utf-8-sig", newline="") as handle:
        split = {int(row["global_idx"]): row["part"] for row in csv.DictReader(handle)}
    if [int(row["global_idx"]) for row in rows] != list(range(len(rows))):
        raise ValueError("dataset.csv global_idx is not contiguous")
    test_idx = np.array([int(row["global_idx"]) for row in rows
                         if split[int(row["global_idx"])] == "test"])
    sequences = [rows[i]["sequence"] for i in test_idx]
    with np.load(EXTERNAL / "pertype_esm2150m.npz", allow_pickle=False) as z:
        original_pt = z["pt"][test_idx].astype(np.float32)
        cn = z["cn"][test_idx].astype(np.float32)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(args.model, local_files_only=True).eval().to(device)
    lut = np.full(128, -1, dtype=np.int64)
    for j, ch in enumerate(ION):
        lut[ord(ch)] = j

    @torch.no_grad()
    def extract(records):
        """Extract per-type means; records are (output position, sequence)."""
        output = np.zeros((len(records), 7, model.config.hidden_size), dtype=np.float32)
        order = sorted(range(len(records)), key=lambda i: len(records[i][1]))
        cursor = 0
        while cursor < len(order):
            max_len = len(records[order[cursor]][1])
            batch_size = max(1, min(8, 1024 // max(1, max_len))) if device == "cuda" else 1
            batch_ids = order[cursor:cursor + batch_size]
            batch_seqs = [records[i][1] for i in batch_ids]
            encoded = tokenizer(batch_seqs, add_special_tokens=True, return_tensors="pt",
                                padding=True)
            encoded = {key: value.to(device) for key, value in encoded.items()}
            hidden = model(**encoded).last_hidden_state.detach().float().cpu()
            for row, record_id in enumerate(batch_ids):
                out_pos, sequence = records[record_id]
                residues = hidden[row, 1:1 + len(sequence)].numpy()
                typ = np.fromiter((lut[ord(c)] if ord(c) < 128 else -1
                                   for c in sequence), dtype=np.int64, count=len(sequence))
                hit = typ >= 0
                acc = np.zeros((7, residues.shape[1]), dtype=np.float32)
                if hit.any():
                    np.add.at(acc, typ[hit], residues[hit])
                    cnt = np.bincount(typ[hit], minlength=7)
                    acc /= np.maximum(cnt, 1)[:, None]
                output[out_pos] = acc
            cursor += len(batch_ids)
            if cursor % 40 < batch_size:
                print(f"[shuffle] extracted {cursor}/{len(order)} on {device}", flush=True)
        return output

    # Guard against silent extraction drift before running the shuffles.
    validation_records = [(i, sequences[i]) for i in range(min(8, len(sequences)))]
    validation = extract(validation_records)
    difference = torch.from_numpy(validation - original_pt[:len(validation)])
    max_abs = float(difference.abs().max().item())
    cosine = []
    for i in range(len(validation)):
        for j in range(7):
            if cn[i, j] > 0:
                a = torch.from_numpy(validation[i, j])
                b = torch.from_numpy(original_pt[i, j])
                cosine.append(float((torch.dot(a, b) / (a.norm() * b.norm())).item()))
    min_cosine = min(cosine)
    print(f"[shuffle] unshuffled validation: max|diff|={max_abs:.6f}, min cosine={min_cosine:.7f}",
          flush=True)
    if max_abs > 0.03 or min_cosine < 0.9995:
        raise ValueError("extraction does not match the frozen ESM2-150M archive")

    pt = np.zeros((args.replicates, len(sequences), 7, model.config.hidden_size),
                  dtype=np.float16)
    seeds = SEED + np.arange(args.replicates)
    for replicate, seed in enumerate(seeds):
        rng = np.random.default_rng(int(seed))
        shuffled = [permute_internal(sequence, rng) for sequence in sequences]
        for original, changed in zip(sequences, shuffled):
            assert len(original) == len(changed)
            assert original[0] == changed[0] and original[-1] == changed[-1]
            assert sorted(original) == sorted(changed)
        records = [(i, sequence) for i, sequence in enumerate(shuffled)]
        pt[replicate] = extract(records).astype(np.float16)
        print(f"[shuffle] completed replicate {replicate + 1}/{args.replicates}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, pt=pt, cn=cn, global_idx=test_idx,
                        rep_seeds=seeds, model=np.array(args.model))
    print(f"[shuffle] saved {args.output}")


if __name__ == "__main__":
    main()
