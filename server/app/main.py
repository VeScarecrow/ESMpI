# -*- coding: utf-8 -*-
"""
ESMpI HTTP service (FastAPI).

Run (development):
    uvicorn app.main:app --host 0.0.0.0 --port 8000
Run (production, single worker keeps one copy of the model in RAM):
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse

from . import __version__, config as Cfg
from .schemas import (SequenceInput, BatchInput, PredictionResult,
                      BatchResult, ResidueCount, Health)
from .pipeline import get_pipeline

app = FastAPI(
    title="ESMpI",
    version=__version__,
    description="Protein isoelectric point prediction: GBMS (pIDB-train-optimized) "
                "nine-pKa physical baseline + ESM-2 150M residual SVR. CPU-only.")


def _validate(sequence: str) -> tuple[str, str | None]:
    """Returns (cleaned_sequence, error_message)."""
    s = "".join(sequence.upper().split())
    if len(s) < Cfg.MIN_RESIDUES:
        return s, "empty sequence after removing whitespace"
    if len(s) > Cfg.MAX_RESIDUES:
        return s, (f"sequence too long: {len(s)} residues "
                   f"(maximum {Cfg.MAX_RESIDUES} for ESM-2)")
    # every letter must exist in the ESM vocabulary
    tok = get_pipeline().tokenizer
    bad = sorted({ch for ch in s if ch not in tok.legal_chars})
    if bad:
        return s, f"unsupported residue character(s): {''.join(bad)}"
    return s, None


def _to_result(item: SequenceInput, pred: dict) -> PredictionResult:
    c = pred["counts"]
    return PredictionResult(
        id=item.id,
        status="ok",
        sequence_length=pred["sequence_length"],
        pI=pred["pI"],
        baseline_pI=pred["baseline_pI"],
        residual=pred["residual"],
        residue_counts=ResidueCount(
            N_term=c[0], C_term=c[1], D=c[2], E=c[3], H=c[4],
            K=c[5], C=c[6], Y=c[7], R=c[8]),
        warnings=pred["warnings"])


@app.get("/health", response_model=Health)
def health():
    pipe = get_pipeline()
    return Health(status="ok", backend=pipe.backend,
                  model="ESM-2 150M + GBMS 9-pKa baseline + RBF-SVR",
                  version=__version__, max_residues=Cfg.MAX_RESIDUES)


@app.get("/", response_class=PlainTextResponse)
def index():
    return ("ESMpI server. POST /predict {\"sequence\": \"...\"} or "
            "POST /batch_predict; GET /health.\n")


@app.post("/predict", response_model=PredictionResult)
def predict(item: SequenceInput):
    s, err = _validate(item.sequence)
    if err:
        raise HTTPException(status_code=400, detail=err)
    pred = get_pipeline().predict([s])[0]
    return _to_result(item, pred)


@app.post("/batch_predict", response_model=BatchResult)
def batch_predict(batch: BatchInput):
    results: list[PredictionResult | None] = [None] * len(batch.sequences)
    valid_seqs, valid_pos = [], []
    n_error = 0
    for i, item in enumerate(batch.sequences):
        s, err = _validate(item.sequence)
        if err:
            results[i] = PredictionResult(
                id=item.id, status="error",
                sequence_length=len(s), error=err)
            n_error += 1
        else:
            valid_seqs.append(s)
            valid_pos.append(i)
    if valid_seqs:
        preds = get_pipeline().predict(valid_seqs)
        for pos, item, pred in zip(valid_pos,
                                   [batch.sequences[i] for i in valid_pos],
                                   preds):
            results[pos] = _to_result(item, pred)
    return BatchResult(n=len(batch.sequences),
                       n_ok=len(batch.sequences) - n_error,
                       n_error=n_error, results=results)
