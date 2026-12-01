# CPU image: runs anywhere, no GPU required.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/app/.cache/huggingface \
    GRADIO_ANALYTICS_ENABLED=False

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 fonts-dejavu-core curl \
    && rm -rf /var/lib/apt/lists/*

# CPU build of PyTorch first (much smaller than the default CUDA build)
RUN pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

RUN useradd --create-home --uid 1000 app && mkdir -p weights && chown -R app:app /app
COPY --chown=app:app src/ src/
COPY --chown=app:app samples/ samples/
USER app

# Download the public COCO checkpoint at build time so the first request is fast.
# rfdetr saves it in the working directory; the build does not fail if the download is unavailable.
RUN python -c "from rfdetr import RFDETRMedium; RFDETRMedium()" || echo "COCO weights will be downloaded at first start"

# Everything the model needs is now inside the image: never reach the network at runtime,
# so the image keeps working even if a download source disappears in the future.
ENV HF_HUB_OFFLINE=1 \
    PYTHONPATH=/app/src \
    WEIGHTS_PATH=/app/weights/checkpoint_best_total.pth \
    EXAMPLES_DIR=/app/samples \
    PORT=7860

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fs http://localhost:${PORT}/health || exit 1

CMD ["sh", "-c", "uvicorn detector.api:app --host 0.0.0.0 --port ${PORT}"]
