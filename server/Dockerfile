# Lightweight CPU-only image. The build toolchain (torch/transformers/sklearn)
# is intentionally NOT installed here; assets/ already contains the exported
# ONNX model and SVR parameters.
#
# The docker.1ms.run prefix is a China-friendly mirror of Docker Hub;
# on networks with direct Hub access it can be replaced by "python:3.12-slim".
FROM docker.1ms.run/library/python:3.12-slim

WORKDIR /app

# install runtime deps first for better layer caching
COPY requirements.txt .
# use a China PyPI mirror by default; override at build time with
# --build-arg PIP_INDEX=https://pypi.org/simple outside China
ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
RUN pip install --no-cache-dir -i ${PIP_INDEX} -r requirements.txt \
    && SP=/usr/local/lib/python3.12/site-packages \
    && rm -rf \
        $SP/onnxruntime/transformers \
        $SP/onnxruntime/quantization \
        $SP/onnxruntime/tools \
        $SP/numpy/tests $SP/numpy/_pyinstaller \
    && find $SP -type d -name __pycache__ -prune -exec rm -rf {} + \
    && find $SP -type d -name tests -prune -exec rm -rf {} + \
    && rm -rf /root/.cache /tmp/* /var/tmp/*

# frozen model assets first, so code-only changes do not invalidate this
# (large) layer
COPY assets ./assets
COPY app ./app

# fp32 is the reference path: its pooled ESM embedding differs from the
# training archive by ~1.5e-3 (ONNX vs torch kernels), which is invisible at
# pI level (~1e-3).  int8 is ~4x smaller and faster but drifts by up to ~0.1
# pI on current onnxruntime builds, so it is opt-in via -e ESMPI_BACKEND=int8.
ENV ESMPI_BACKEND=fp32
# ESMPI_THREADS defaults to min(4, cores) via app/config.py; override with
# podman run -e ESMPI_THREADS=N if the host needs a different setting.

EXPOSE 8000

# one worker = one copy of the ~150 MB model resident in RAM
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
