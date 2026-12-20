# -*- coding: utf-8 -*-
"""Build the ONNX runtime assets for the ESMpI server.

Run on a BUILD machine that has torch + transformers (NOT needed at deploy
time; the runtime only needs numpy + onnxruntime + fastapi + uvicorn):

    python tools/build_assets.py

Produces under assets/:
    esm2_vocab.json        character vocabulary for the torch-free tokenizer
    esm2_150m_fp32.onnx    full-precision ESM-2 150M (last_hidden_state)
    esm2_150m_int8.onnx    dynamic INT8 weight quantization

The ONNX export covers the frozen ESM-2 150M encoder only — it is independent
of the paper's pKa baseline and pooling weights. The SVR asset
(``esmpi_svr.npz``) is exported from the paper model by ``tools/build_svr.py``.

The encoder is facebook/esm2_t30_150M_UR50D, the same checkpoint used for the
canonical ``data/external/pertype_esm2150m.npz`` archive, so server embeddings
and training embeddings share one definition (verified below on short and
windowed inputs).
"""
import os
import sys
import json
import time
import warnings

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER_ROOT = os.path.dirname(HERE)
REPO_ROOT = os.path.dirname(SERVER_ROOT)
ASSET_DIR = os.path.join(SERVER_ROOT, "assets")
os.makedirs(ASSET_DIR, exist_ok=True)
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SERVER_ROOT)

MODEL_NAME = "facebook/esm2_t30_150M_UR50D"
SMOKE_N = 16

t_start = time.time()


def log(msg):
    print(f"[{time.time()-t_start:7.1f}s] {msg}", flush=True)


# ----------------------------------------------------------------------
# 0. canonical dataset
# ----------------------------------------------------------------------
from esmpi.dataset import EXTERNAL, load_master, load_split  # noqa: E402

df = load_master()
part = load_split("pidb").reindex(df.global_idx).to_numpy()
tr, te = part == "train", part == "test"
seqs_tr = df["sequence"][tr].tolist()
seqs_te = df["sequence"][te].tolist()
all_seqs = df["sequence"].tolist()
lens = np.array([len(s) for s in all_seqs])
log(f"dataset loaded: {tr.sum()} train + {te.sum()} test; "
    f"residue length min/median/max = {lens.min()}/{int(np.median(lens))}/"
    f"{lens.max()}")

# ----------------------------------------------------------------------
# 1. vocabulary + tokenizer bit-exactness
# ----------------------------------------------------------------------
import torch  # noqa: E402
from transformers import AutoTokenizer, AutoModel  # noqa: E402

log("loading HuggingFace tokenizer/model ...")
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
with open(os.path.join(ASSET_DIR, "esm2_vocab.json"), "w",
          encoding="utf-8") as f:
    json.dump(tok.get_vocab(), f, ensure_ascii=False)

from app.tokenizer_esm import EsmTokenizerLite  # noqa: E402

lite = EsmTokenizerLite(os.path.join(ASSET_DIR, "esm2_vocab.json"))
mismatch = 0
for s in all_seqs:
    ref = tok(s, add_special_tokens=True)["input_ids"]
    got = lite.encode(s)
    if ref != got:
        mismatch += 1
        if mismatch <= 3:
            log(f"  TOKENIZER MISMATCH on {s[:20]}...: ref={ref[:12]} "
                f"got={got[:12]}")
log(f"tokenizer bit-exact check: {len(all_seqs)-mismatch}/{len(all_seqs)} "
    f"identical to HuggingFace")
assert mismatch == 0, "lite tokenizer disagrees with HuggingFace tokenizer"

# ----------------------------------------------------------------------
# 2. export fp32 ONNX (dynamic batch / sequence length)
# ----------------------------------------------------------------------
fp32_path = os.path.join(ASSET_DIR, "esm2_150m_fp32.onnx")
model = AutoModel.from_pretrained(MODEL_NAME).eval()
dummy_ids = torch.zeros((1, 8), dtype=torch.long)
dummy_mask = torch.ones((1, 8), dtype=torch.long)
log("exporting fp32 ONNX ...")
with torch.no_grad():
    torch.onnx.export(
        model, (dummy_ids, dummy_mask), fp32_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                      "attention_mask": {0: "batch", 1: "seq"},
                      "last_hidden_state": {0: "batch", 1: "seq"}},
        opset_version=17, dynamo=False)
size_fp32 = os.path.getsize(fp32_path) / 1e6
log(f"fp32 ONNX saved: {size_fp32:.1f} MB")

# quick correctness: torch vs onnx on one batch of 4 sequences
import onnxruntime as ort  # noqa: E402

so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession(fp32_path, sess_options=so,
                            providers=["CPUExecutionProvider"])
ids_np, mask_np = lite.batch_encode(seqs_te[:4])
with torch.no_grad():
    ref_h = model(torch.as_tensor(ids_np),
                  attention_mask=torch.as_tensor(mask_np)
                  ).last_hidden_state.numpy()
got_h = sess.run(["last_hidden_state"],
                 {"input_ids": ids_np, "attention_mask": mask_np})[0]
log(f"ONNX vs torch last_hidden_state max|d| = "
    f"{np.abs(ref_h-got_h).max():.2e}")

# ----------------------------------------------------------------------
# 3. dynamic INT8 quantization (weights of MatMul/Gemm)
# ----------------------------------------------------------------------
from onnxruntime.quantization import quantize_dynamic, QuantType  # noqa: E402

int8_path = os.path.join(ASSET_DIR, "esm2_150m_int8.onnx")
log("quantizing to INT8 ...")
quantize_dynamic(model_input=fp32_path, model_output=int8_path,
                 weight_type=QuantType.QInt8)
size_int8 = os.path.getsize(int8_path) / 1e6
log(f"int8 ONNX saved: {size_int8:.1f} MB "
    f"({size_int8/size_fp32*100:.0f}% of fp32)")

# ----------------------------------------------------------------------
# 4. ONNX pooled embeddings vs the canonical training archive
#    (short proteins + the longest proteins -> windowed path)
# ----------------------------------------------------------------------
from app.pipeline import PIESMPipeline  # noqa: E402

with np.load(EXTERNAL / "pertype_esm2150m.npz", allow_pickle=False) as z:
    pt_all, cn_all = z["pt"].astype(np.float64), z["cn"].astype(np.float64)
wc = cn_all * np.array([0.015625, 1.0, 1.0, 0.5, 1.0, 0.015625, 4.0])[None, :]
X_all = (np.einsum("nk,nkh->nh", wc, pt_all)
         / np.clip(wc.sum(1, keepdims=True), 1e-9, None)).astype(np.float32)
len_tr = np.array([len(s) for s in seqs_tr])
len_te = np.array([len(s) for s in seqs_te])
checks = [
    ("fp32 short(16)", "fp32", seqs_te[:SMOKE_N], X_all[te][:SMOKE_N]),
    ("int8 short(16)", "int8", seqs_te[:SMOKE_N], X_all[te][:SMOKE_N]),
    ("fp32 longest-test", "fp32",
     [seqs_te[int(len_te.argmax())]], X_all[te][int(len_te.argmax())][None, :]),
    ("fp32 longest-train(windowed)", "fp32",
     [seqs_tr[int(len_tr.argmax())]], X_all[tr][int(len_tr.argmax())][None, :]),
]
for tag, backend, sqs, ref in checks:
    pipe = PIESMPipeline(backend=backend)
    v = pipe._embed_pool640(sqs)
    dd = np.abs(v.astype(np.float64) - ref.astype(np.float64))
    log(f"pooled640 {tag:30s} len={[len(s) for s in sqs]} "
        f"max|d|={dd.max():.3e} mean|d|={dd.mean():.3e}")

log("DONE. assets ready in " + ASSET_DIR)
