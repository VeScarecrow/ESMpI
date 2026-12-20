# -*- coding: utf-8 -*-
"""
Minimal, dependency-free ESM-2 tokenizer.

The ESM-2 vocabulary for protein sequences is effectively character-level:
every amino-acid letter is a single token and protein sequences never trigger
BPE merges. This module reproduces the HuggingFace tokenizer behaviour using
only the exported vocabulary JSON, so the inference server needs neither
torch nor transformers.

Bit-exact identity with the official tokenizer on all 2,324 dataset
sequences is verified by tools/build_assets.py at export time.
"""
import json
import numpy as np


class EsmTokenizerLite:
    def __init__(self, vocab_json_path: str):
        with open(vocab_json_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        self.token_to_id = vocab
        self.cls_id = vocab["<cls>"]
        self.pad_id = vocab["<pad>"]
        self.eos_id = vocab["<eos>"]
        self.unk_id = vocab["<unk>"]
        # single-character tokens (letters + '.', '-', ...), excluding the
        # four multi/special-character entries such as '<null_1>'
        self._char_ids = {c: i for c, i in vocab.items() if len(c) == 1}
        self.legal_chars = set(self._char_ids)

    def encode(self, sequence: str) -> list[int]:
        """Encode one sequence (already upper-cased / whitespace-stripped)."""
        ids = [self.cls_id]
        for ch in sequence:
            ids.append(self._char_ids.get(ch, self.unk_id))
        ids.append(self.eos_id)
        return ids

    def batch_encode(self, sequences: list[str]):
        """Right-pad a list of raw sequences. Returns (input_ids, mask)."""
        enc = [self.encode(s.upper().replace(" ", "").replace("\n", ""))
               for s in sequences]
        maxlen = max(len(e) for e in enc)
        ids = np.full((len(enc), maxlen), self.pad_id, dtype=np.int64)
        mask = np.zeros((len(enc), maxlen), dtype=np.int64)
        for i, e in enumerate(enc):
            ids[i, :len(e)] = e
            mask[i, :len(e)] = 1
        return ids, mask

    def illegal_chars(self, sequence: str) -> set[str]:
        return {ch for ch in sequence.upper() if ch not in self._char_ids}
