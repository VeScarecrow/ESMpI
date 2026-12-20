# -*- coding: utf-8 -*-
"""The residual SVR and the cross-validation helpers around it.

ESMpI does not learn pI end to end.  It learns the correction to the physical
baseline: the SVR is fitted on ``pI_measured - pI_HH``, so the model only has
to explain what the charge balance gets wrong.  Two estimators live here, the
ESMpI residual model and the IPC2.protein.svr.19 reproduction that is trained
on the nineteen literature features.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# The 19 literature pI columns of the IPC2.svr.19 feature block
F19 = ["pI_Bjellqvist", "pI_DTASelect", "pI_Dawson", "pI_EMBOSS", "pI_Grimsley",
       "pI_IPC2_peptide", "pI_IPC2_protein", "pI_IPC_peptide", "pI_IPC_protein",
       "pI_Lehninger", "pI_Nozaki", "pI_Patrickios", "pI_Rodwell", "pI_Sillero",
       "pI_Solomon", "pI_Thurlkill", "pI_Toseland", "pI_Wikipedia", "pI_ProMoST"]

KF_SEED = 71923
N_FOLDS = 5


def rmse(a, b) -> float:
    """Root-mean-square difference between two arrays."""
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def make_esm_svr():
    """ESMpI residual model: StandardScaler + RBF-SVR (C=0.5, eps=0.05)."""
    return make_pipeline(StandardScaler(),
                         SVR(kernel="rbf", C=0.5, gamma="scale", epsilon=0.05,
                             cache_size=2000))


def make_f19_svr():
    """IPC2.protein.SVR reproduction: C=1.0, eps=0.12."""
    return make_pipeline(StandardScaler(),
                         SVR(kernel="rbf", C=1.0, gamma="scale", epsilon=0.12,
                             cache_size=2000))


def sample_weight(y):
    """Up-weight the alkaline tail, where the physical baseline is weakest."""
    return 1.0 + np.maximum(np.abs(y) - 9.0, 0.0)


def oof_residual(make_est, X, residual, y, baseline, sw, seed=KF_SEED):
    """5-fold OOF pI predictions from a residual model and their RMSE."""
    kf = KFold(N_FOLDS, shuffle=True, random_state=seed)
    oof = np.zeros(len(residual))
    for tr, va in kf.split(X):
        est = make_est()
        est.fit(X[tr], residual[tr], svr__sample_weight=sw[tr])
        oof[va] = est.predict(X[va])
    pred = baseline + oof
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    return pred, rmse


def oof_predict(make_est, X, y, seed=KF_SEED):
    """5-fold OOF predictions for a direct (non-residual) estimator."""
    kf = KFold(N_FOLDS, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, va in kf.split(X):
        est = make_est()
        est.fit(X[tr], y[tr])
        oof[va] = est.predict(X[va])
    rmse = float(np.sqrt(np.mean((oof - y) ** 2)))
    return oof, rmse


def fit_full_predict(make_est, X, residual, sw, Xte, baseline_te):
    """Retrain on all training data, return test predictions and the estimator."""
    est = make_est()
    est.fit(X, residual, svr__sample_weight=sw)
    return baseline_te + est.predict(Xte), est


def metrics(y, p):
    e = np.asarray(p, float) - np.asarray(y, float)
    ss = 1.0 - np.sum(e ** 2) / np.sum((y - np.mean(y)) ** 2)
    return {"RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MAE": float(np.mean(np.abs(e))),
            "R2": float(ss),
            "outlier_rate": float(np.mean(np.abs(e) > 0.5))}
