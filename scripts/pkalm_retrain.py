# -*- coding: utf-8 -*-
"""Retrain pKALM's protein-level pI model on the pIDB training block.

The officially released pKALM was trained on a pool that overlaps the held-out
proteins, so its archived web-service predictions
(``pkalm_per_protein.csv``) are not comparable.  Retraining it on the training
partition makes the comparison fair.  The architecture is copied from the
official implementation (github.com/xu-shi-jie/pKALM,
models/model.py:pIProtein):

    Embedding(21, dim) -> RNN(BiGRU, layers) -> masked mean over titratable
    positions -> Linear(dim, 1)

Data and mask follow models/dataset.py:pIDataset: positions whose residue is in
"RHKDECY", plus the first and last positions.  dim=128, layers=4 and
batch_size=32 are taken from the published checkpoint name (the official
train_prot_pi.yaml and weights are gated on HuggingFace); the remaining
optimisation settings are selected on training-partition CV only.  5-fold
cross-validation is used and the fold-averaged prediction is reported.

Outputs (overwrite the frozen snapshot; requires torch)
  data/external/legacy/pkalm_retrained_per_protein.csv
  data/external/legacy/pkalm_retrained_folds.csv
  data/external/legacy/pkalm_retrained_metrics.csv   RMSE 0.879 on the test block

Usage   python -m scripts.pkalm_retrain [--epochs 100] [--folds 5]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from esmpi.dataset import DERIVED, EXTERNAL  # noqa: E402

LEG = EXTERNAL / "legacy"
AA_STR = "ACDEFGHIKLMNPQRSTVWYX"
AA_TO_IDX = {a: i for i, a in enumerate(AA_STR)}
TITRATABLE = set("RHKDECY")


class Model(torch.nn.Module):
    def __init__(self, dim: int, layers: int):
        super().__init__()
        self.emb = torch.nn.Embedding(21, dim)
        self.rnn = torch.nn.GRU(dim, dim, num_layers=layers,
                                batch_first=True, bidirectional=True)
        self.fc = torch.nn.Sequential(torch.nn.Linear(dim * 2, dim),
                                      torch.nn.ReLU())
        self.out = torch.nn.Linear(dim, 1)

    def forward(self, seqs, masks):
        x = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True)
        m = torch.nn.utils.rnn.pad_sequence(masks, batch_first=True)
        x = self.emb(x)
        x, _ = self.rnn(x)
        x = self.fc(x)
        x = torch.stack([xi[mi].mean(dim=0) for xi, mi in zip(x, m)])
        return self.out(x).squeeze(-1)


def encode(seq: str):
    ids = torch.tensor([AA_TO_IDX.get(a, 20) for a in seq], dtype=torch.long)
    mask = torch.tensor([a in TITRATABLE for a in seq], dtype=torch.bool)
    mask[0] = mask[-1] = True
    return ids, mask


def batchify(ids, masks, ys, idx):
    return ([ids[i] for i in idx], [masks[i] for i in idx],
            torch.tensor([ys[i] for i in idx], dtype=torch.float32))


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def predict(model, ids, masks, idx, device, bs=64):
    model.eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(idx), bs):
            part = idx[k:k + bs]
            x, m, _ = batchify(ids, masks, [0.0] * len(ids), part)
            out.append(model([t.to(device) for t in x],
                             [t.to(device) for t in m]).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    split = pd.read_csv(DERIVED / "pidb_split.csv")
    data = pd.read_csv(DERIVED / "dataset.csv", usecols=["global_idx", "sequence", "exp_pI"])
    df = split.merge(data, on="global_idx", validate="one_to_one")
    train = df[df.part == "train"].reset_index(drop=True)
    test = df[df.part == "test"].reset_index(drop=True)
    print(f"train {len(train)}  test {len(test)}", flush=True)

    tr_ids = [encode(s)[0] for s in train.sequence]
    tr_mask = [encode(s)[1] for s in train.sequence]
    tr_y = train.exp_pI.to_numpy(float)
    te_ids = [encode(s)[0] for s in test.sequence]
    te_mask = [encode(s)[1] for s in test.sequence]
    te_y = test.exp_pI.to_numpy(float)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_pred = np.zeros((args.folds, len(test)))
    rows = []
    for fold, (fit_idx, val_idx) in enumerate(kf.split(train)):
        torch.manual_seed(args.seed + fold)
        np.random.seed(args.seed + fold)
        model = Model(args.dim, args.layers).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        steps = (len(fit_idx) + args.bs - 1) // args.bs
        total = max(1, args.epochs * steps)
        warm = int(args.warmup * total)

        def lr_lambda(step):
            if step < warm:
                return (step + 1) / max(1, warm)
            prog = (step - warm) / max(1, total - warm)
            return 0.5 * (1.0 + np.cos(np.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        lossf = torch.nn.MSELoss()
        best, best_state, bad = np.inf, None, 0
        for epoch in range(args.epochs):
            model.train()
            order = np.random.permutation(fit_idx)
            for k in range(0, len(order), args.bs):
                x, m, y = batchify(tr_ids, tr_mask, tr_y, order[k:k + args.bs])
                opt.zero_grad()
                pred = model([t.to(device) for t in x], [t.to(device) for t in m])
                loss = lossf(pred, y.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            pv = predict(model, tr_ids, tr_mask, val_idx, device)
            val = rmse(pv, tr_y[val_idx])
            if val < best - 1e-4:
                best, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    break
        model.load_state_dict(best_state)
        fold_pred[fold] = predict(model, te_ids, te_mask, np.arange(len(test)), device)
        rows.append({"fold": fold, "epochs_run": epoch + 1, "val_RMSE": best,
                     "test_RMSE": rmse(fold_pred[fold], te_y)})
        print(f"fold {fold}: epochs={epoch + 1} val={best:.4f} "
              f"test={rows[-1]['test_RMSE']:.4f}", flush=True)

    pred = fold_pred.mean(axis=0)
    out = test[["global_idx", "exp_pI"]].copy()
    out["pred_pKALM_retrained"] = pred
    for f in range(args.folds):
        out[f"fold{f}"] = fold_pred[f]
    out.to_csv(LEG / "pkalm_retrained_per_protein.csv", index=False)
    pd.DataFrame(rows).to_csv(LEG / "pkalm_retrained_folds.csv", index=False)

    err = pred - te_y
    summary = {"method": "pKALM_pIDBretrain", "n": len(test), "RMSE": rmse(pred, te_y),
               "MAE": float(np.abs(err).mean()),
               "R2": float(1 - (err ** 2).sum() / ((te_y - te_y.mean()) ** 2).sum()),
               "outlier_rate": float((np.abs(err) > 0.5).mean())}
    pd.DataFrame([summary]).to_csv(LEG / "pkalm_retrained_metrics.csv", index=False)
    print(summary)


if __name__ == "__main__":
    main()
