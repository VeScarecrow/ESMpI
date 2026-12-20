# ESMpI-Server

蛋白质等电点（pI）预测 HTTP 服务：**GBMS 九参数 Henderson–Hasselbalch 物理基线
（在训练划分上拟合，见 `results/tables/pka_scale.csv`）+ ESM-2 150M 残基嵌入
（嵌套交叉验证权重池化，见 `results/tables/pooling_weights.csv`）
+ RBF-SVR 残差修正**，留出集 RMSE 0.8160。

纯 **CPU** 运行，**不依赖 torch / transformers / scikit-learn**：ESM 已导出为
ONNX（INT8 动态量化 + FP32 双档），SVR 与 StandardScaler 已转为 numpy 参数，
物理 pI 为自包含二分求根。Windows 与 Linux（无 GPU）同一套代码、同一份模型资产。

> **模型资产不在 git 里。** 两个 ONNX（FP32 ~566 MB、INT8 ~144 MB）超过 GitHub
> 单文件 100 MB 限制，作为 **GitHub Release 资产**分发，不占 LFS 额度。克隆后先获取：
> `python server/tools/fetch_assets.py`（默认只下 FP32，~566 MB；`--all` 两个都下；
> `--backend int8` 只要量化版）。小资产 `esmpi_svr.npz`、`esm2_vocab.json` 已随仓库提交。
> 只用 Python API 或跑 `Benchmark/` 则**无需**这两个 ONNX。

---

## 1. 目录结构

```
server/
├── app/                     # 服务与推理代码（运行时只需要这个目录 + assets/）
│   ├── main.py              # FastAPI 路由
│   ├── schemas.py           # 请求/响应数据契约
│   ├── pipeline.py          # 端到端推理（ONNX 前向 → 7类池化 → SVR → 物理pI）
│   ├── physics.py           # 九参数 Henderson–Hasselbalch pI 二分引擎（numpy）
│   ├── tokenizer_esm.py     # 免 torch 的 ESM 字符级 tokenizer
│   ├── svr_numpy.py         # RBF-SVR 纯 numpy 推理
│   └── config.py            # 常量与环境变量
├── assets/                  # 冻结模型资产（构建机一次性产出）
│   ├── esm2_vocab.json      # ESM-2 词表
│   ├── esm2_150m_int8.onnx  # INT8 量化模型，151 MB（可选，快速模式）
│   ├── esm2_150m_fp32.onnx  # 全精度模型，594 MB（默认，复现口径）
│   └── esmpi_svr.npz        # StandardScaler 均值/尺度 + SVR 支持向量/系数
├── tools/                   # 仅构建/验证用（部署机不需要）
│   ├── build_svr.py         # 从仓库模型重导出 SVR 资产（需训练环境）
│   ├── verify_server.py     # pIDB 测试集（396 条）精度验证
│   └── bench_latency.py     # CPU 延迟基准
├── tests/test_api.py        # 接口测试（pytest + TestClient）
├── requirements.txt         # 运行时依赖（很轻）
├── Dockerfile               # Linux CPU 容器（python:3.12-slim）
└── run_server.bat / .sh     # 本机直接启动脚本
```

模型资产由 `scripts/export_models.py` + `server/tools/build_svr.py` 从仓库
模型束（`data/derived/models/esm2150m__GBMS_pIDB.joblib`）导出；ONNX 模型与
训练环境无关（ESM-2 150M 权重固定）。

---

## 2. 快速开始（Podman 部署，推荐用于 Linux 服务器）

### 2.1 构建与运行

```bash
# 在 server/ 目录下构建（首次约 3–5 分钟，取决于网速）
podman build -t esmpi-server:latest .

# 启动（容器只暴露 HTTP，不使用 GPU）
podman run --rm -p 8000:8000 esmpi-server:latest

# 测试
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"id":"lysozyme","sequence":"KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"}'
```

构建说明：

- 基础镜像默认走国内镜像源 `docker.1ms.run/library/python:3.12-slim`；pip 默认
  清华源。可直连 Docker Hub 时改回 `python:3.12-slim`，或
  `podman build --build-arg PIP_INDEX=https://pypi.org/simple -t esmpi-server:latest .`
- 镜像内置 **fp32 与 int8 两套 ONNX**（解压后约 800 MB），默认
  `ESMPI_BACKEND=fp32`：396 条 pIDB-test 上 fp32 与主链路
  `pI_ESM_GBMS` 逐蛋白 `max|d| = 9.1e-05`、RMSE 0.8159853（参考 0.8159863）。
- `-e ESMPI_BACKEND=int8` 可换体积小、速度快的量化后端，但量化误差会放大：
  在 onnxruntime 1.32 + numpy 2.5 上实测逐蛋白 `max|d| = 0.097`、
  `mean|d| = 0.014`、RMSE 0.8167339，**不适合**需要与论文/主链路逐蛋白对齐的场合。
- `podman save` / `load` 可离线迁移镜像（与 Docker 格式兼容）。

### 2.2 安装 Podman（目标服务器上）

**RHEL / CentOS / Rocky / AlmaLinux 8+（官方源自带）：**

```bash
sudo dnf install -y podman
podman --version    # 验证
```

**Ubuntu 20.04（官方 apt 无 podman）：**

```bash
# 方案 A：静态二进制（对 glibc 无要求，固定 5.8.7 版）
curl -fsSL -o podman-linux-amd64.tar.gz \
  https://github.com/mgoltzsche/podman-static/releases/download/v5.8.7/podman-linux-amd64.tar.gz
tar -xzf podman-linux-amd64.tar.gz
sudo cp -r podman-linux-amd64/usr podman-linux-amd64/etc /
sudo apt install -y uidmap
# rootless 必需：每个用户只能有一条 subuid/subgid 记录（先检查再追加）
cat /etc/subuid /etc/subgid
echo "$(id -un):100000:65536" | sudo tee -a /etc/subuid
echo "$(id -gn):100000:65536" | sudo tee -a /etc/subgid
podman --version

# 方案 B：Debian 11+ / Ubuntu 20.10+
sudo apt update && sudo apt install -y podman
```

rootless 模式首次使用需 `podman system migrate`（每用户一次性）。

### 2.3 运行时线程数

```bash
podman run --rm -p 8000:8000 -e ESMPI_THREADS=4 esmpi-server:latest
podman run --rm -p 8000:8000 --cpus=2 -e ESMPI_THREADS=2 esmpi-server:latest
```

- 4 核机器设 4 线程（默认，不用改）；2 核机器 2 线程；8+ 核仍建议 4。
- 小模型单条推理的瓶颈在固定开销而非矩阵乘，线程过多反而变慢。

### 2.4 离线服务器镜像导入

```bash
podman save esmpi-server:latest -o esmpi-server.tar   # 联网机导出
podman load -i esmpi-server.tar                        # 目标机加载
podman run --rm -p 8000:8000 esmpi-server:latest
```

## 3. Linux 裸机部署（无容器 / 内网离线）

目标机要求：Python 3.9+，x86_64。

```bash
cd server
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # numpy / onnxruntime / fastapi / uvicorn / pydantic
bash run_server.sh                        # 默认 0.0.0.0:8000
```

## 4. Windows 本地运行

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
run_server.bat
```

启动后打开 http://localhost:8000/docs 可见交互式 API 文档（Swagger UI）。

---

## 5. HTTP 接口

### `GET /health`

```json
{"status":"ok","backend":"int8","model":"ESM-2 150M + GBMS 9-pKa baseline + RBF-SVR",
 "version":"1.0.0","max_residues":10000}
```

### `POST /predict` — 单条预测

| 字段 | 类型 | 说明 |
|---|---|---|
| `sequence` | string，必填 | 氨基酸一字母序列，大小写不敏感；长度 1–10000 |
| `id` | string，可选 | 自定义标识，原样回显 |

响应字段：`pI`（最终预测 = `baseline_pI` + `residual`）、`baseline_pI`（纯九参数
物理模型 pI，GBMS pKa）、`residual`（ESM-SVR 残差修正）、
`residue_counts`（D/E/H/K/C/Y/R 计数与两端）、`warnings`。

成功响应（本机 fp32 实测；`ESMPI_BACKEND=int8` 时 pI=10.6049、residual=2.2048）：

```json
{
  "id": "lysozyme",
  "status": "ok",
  "sequence_length": 129,
  "pI": 10.6364,
  "baseline_pI": 8.4000,
  "residual": 2.2364,
  "residue_counts": {"D": 7, "E": 2, "H": 1, "K": 6, "C": 8, "Y": 3, "R": 11, "N_term": 1, "C_term": 1},
  "warnings": [],
  "error": null
}
```

错误响应两类（前端均需处理）：

- **HTTP 400** — 业务校验失败，`detail` 为字符串（空白序列 / 词表外字符 /
  超过 10000 残基）。
- **HTTP 422** — 请求体不是合法 JSON / 缺 `sequence` 字段，`detail` 为 pydantic
  结构体。

批量预测：`sequences` 字段传**对象数组**（每项 `{"id": ..., "sequence": ...}`，
无 64 条硬上限），单条失败不影响其余，逐条返回 `status: "ok" | "error"`。

---

## 6. 精度验证

```bash
# 训练环境（repo 根目录的 python）：
python tools/build_svr.py        # 从仓库模型导出 SVR 资产并断言逐蛋白一致
python tools/verify_server.py --full   # 396 条 pIDB-test 端到端 + 延迟
```

预期结果（本机 podman + onnxruntime 1.32 + numpy 2.5 实测）：

- **fp32**：与 `per_protein_test.csv` 的 `pI_ESM_GBMS` 逐蛋白 `max|d| = 9.1e-05`、
  `mean|d| = 2.2e-05`，RMSE 0.8159853（参考 0.8159863）；物理 `baseline_pI` 与
  `pI_GBMS` 完全一致（`max|d| = 0`）。
- **int8**：`max|d| = 0.097`、`mean|d| = 0.014`，RMSE 0.8167339——量化噪声远大于
  早先记录的 0.006，故镜像默认改为 fp32。

## 7. 测试

```bash
cd server && python -m pytest tests/ -q
```
