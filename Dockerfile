FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/backend:/app \
    APP_ENV=production \
    PORT=8000 \
    MPLCONFIGDIR=/tmp/matplotlib \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    SAMPLE_MEDIA_DIR=/tmp/sample_test_media \
    NEUROSCREEN_ARTIFACTS_DIR=/var/data/model_artifacts \
    REQUIRE_MODEL_ARTIFACTS=true

WORKDIR /app

# Required Linux shared libraries for headless OpenCV, MediaPipe, CatBoost/OpenMP, and FFmpeg video decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch wheels first to avoid multi-GB CUDA downloads on Render CPU services
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1 \
    && pip install -r /app/backend/requirements.txt \
    && pip uninstall -y opencv-python opencv-contrib-python || true \
    && pip install --no-deps opencv-contrib-python-headless==5.0.0.93

# Copy backend application and ML / vision engine code (private weights and datasets supplied at runtime)
COPY backend /app/backend
COPY ml_engine /app/ml_engine
RUN ln -sfn /app/backend/app /app/app

# Dedicated unprivileged runtime user and restricted writable storage/cache directories
RUN groupadd --system --gid 10001 neuroscreen \
    && useradd --system --uid 10001 --gid neuroscreen --home-dir /app --shell /usr/sbin/nologin neuroscreen \
    && mkdir -p /tmp/matplotlib /tmp/ultralytics /tmp/sample_test_media /var/data/model_artifacts /var/data/media /app/backend/storage/media /app/backend/backups \
    && chmod 700 /var/data /var/data/media /app/backend/storage /app/backend/storage/media /app/backend/backups \
    && chown -R neuroscreen:neuroscreen /app /var/data /tmp/matplotlib /tmp/ultralytics /tmp/sample_test_media

# Verify critical CV/ML imports resolve in Linux headless environment during image build
RUN python -c "import cv2, mediapipe, ultralytics, torch, matplotlib, catboost, shap; print('Runtime imports OK')"

USER neuroscreen

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; p=os.environ.get('PORT','8000'); urllib.request.urlopen(f'http://127.0.0.1:{p}/api/v1/health', timeout=5)"

# Fetch/verify private model artifacts at container runtime (never via build args or image layers),
# then launch existing FastAPI entrypoint with strictly 1 Uvicorn worker.
CMD ["sh", "-c", "python /app/backend/scripts/fetch_model_artifacts.py && exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
