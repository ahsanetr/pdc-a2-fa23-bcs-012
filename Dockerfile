# Web app image for the Food-101 classifier (CPU only).
# Build from the repository root after model.pt and metrics.json were downloaded there.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# CPU-only PyTorch wheels keep the image small (no CUDA libraries).
RUN pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

COPY app/requirements.txt .
RUN pip install -r requirements.txt

COPY app/ .
# The model and the metrics that describe it are packaged together.
COPY model.pt metrics.json ./

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
