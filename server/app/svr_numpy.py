# -*- coding: utf-8 -*-
"""
RBF epsilon-SVR inference in pure numpy.

Reproduces sklearn.svm.SVR(kernel='rbf') on standardized inputs:
    y = sum_i dual_coef_i * exp(-gamma * ||x - sv_i||^2) + intercept

The support vectors exported from sklearn live in the *standardized* feature
space, so callers must standardize with the exported mean/scale first.
"""
import numpy as np


class NumpyRbfSVR:
    def __init__(self, npz_path: str):
        z = np.load(npz_path)
        self.mean = z["scaler_mean"].astype(np.float64)       # (640,)
        self.scale = z["scaler_scale"].astype(np.float64)     # (640,)
        self.sv = z["support_vectors"].astype(np.float64)     # (n_sv, 640)
        self.dual_coef = z["dual_coef"].astype(np.float64)    # (n_sv,)
        self.intercept = float(np.atleast_1d(z["intercept"])[0])
        self.gamma = float(z["gamma"])
        self.C = float(z["C"])
        self.epsilon = float(z["epsilon"])

    def predict(self, x) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        xs = (x - self.mean) / self.scale
        # squared euclidean distances via expansion (640 dims, ~1.5k SVs)
        d2 = (np.sum(xs ** 2, axis=1, keepdims=True)
              + np.sum(self.sv ** 2, axis=1)[None, :]
              - 2.0 * xs @ self.sv.T)
        np.maximum(d2, 0.0, out=d2)
        return (np.exp(-self.gamma * d2) @ self.dual_coef
                + self.intercept)
