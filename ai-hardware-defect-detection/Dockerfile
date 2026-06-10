# AI Hardware Defect Detection - Production Docker Image
FROM python:3.11-slim

LABEL maintainer="AI Hardware Defect Detection"
LABEL description="YOLOv11-based industrial defect detection system"

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# System dependencies for OpenCV and display
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

# Create required directories
RUN mkdir -p results/logs results/predictions results/uploads results/training_runs \
    models/weights dataset/images/train dataset/images/val dataset/images/test \
    dataset/labels/train dataset/labels/val dataset/labels/test

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/health')" || exit 1

CMD ["python", "scripts/run_api.py"]
