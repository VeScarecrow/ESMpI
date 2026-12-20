# -*- coding: utf-8 -*-
"""
HTTP request/response contracts (REST API, JSON).

Endpoints
---------
GET  /health           -> liveness + which ONNX backend is loaded
POST /predict          -> one protein
POST /batch_predict    -> many proteins in one ONNX batch (faster than N calls)

Design notes
------------
* ``id`` is optional and echoed verbatim so callers can join results.
* ``pI``            is the final pI-ESM prediction (physical baseline + SVR residual).
* ``baseline_pI``   is the pure 9-pKa Henderson-Hasselbalch pI (GBMS scale fitted on the training partition).
* ``residual``      equals pI - baseline_pI (the learned ESM correction).
* Per-protein errors inside a batch do not abort the whole request: the
  offending entry comes back with ``status="error"`` and an ``error`` message.
"""
from typing import Optional
from pydantic import BaseModel, Field


class SequenceInput(BaseModel):
    sequence: str = Field(
        ..., min_length=1,
        description="Amino-acid sequence (one-letter codes, case-insensitive).")
    id: Optional[str] = Field(
        None, description="Optional caller-chosen identifier, echoed in the response.")


class BatchInput(BaseModel):
    sequences: list[SequenceInput] = Field(
        ..., min_length=1, description="List of sequences to predict in one batch.")


class ResidueCount(BaseModel):
    D: int
    E: int
    H: int
    K: int
    C: int
    Y: int
    R: int
    N_term: int = 1
    C_term: int = 1


class PredictionResult(BaseModel):
    id: Optional[str] = None
    status: str = Field("ok", description="ok | error")
    sequence_length: int
    pI: Optional[float] = Field(None, description="Final pI-ESM prediction.")
    baseline_pI: Optional[float] = Field(
        None, description="9-pKa Henderson-Hasselbalch physical baseline.")
    residual: Optional[float] = Field(None, description="ESM-SVR correction term.")
    residue_counts: Optional[ResidueCount] = None
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = None


class BatchResult(BaseModel):
    status: str = "ok"
    n: int
    n_ok: int
    n_error: int
    results: list[PredictionResult]


class Health(BaseModel):
    status: str
    backend: str
    model: str
    version: str
    max_residues: int
