"""Food-101 classifier web app (PDC Assignment 2, FA23-BCS-012).

GET  /accuracy -> the values of metrics.json (written by kaggle/train.py for the served model)
POST /predict  -> multipart upload, file field "image" -> {"label": ..., "confidence": ...}
"""
import json
import os
from pathlib import Path

import torch
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile

from preprocess import eval_image, normalize

HERE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", HERE / "model.pt"))
METRICS_PATH = Path(os.environ.get("METRICS_PATH", HERE / "metrics.json"))
FIELDS = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")

# Sorted, exactly like kaggle/train.py numbers the classes (classes.txt itself is not fully sorted).
CLASSES = sorted(l.strip() for l in open(HERE / "classes.txt") if l.strip())
METRICS = json.loads(METRICS_PATH.read_text())


def load_model():
    """model.pt is a plain torchvision state_dict (no "module." prefix); it loads on CPU."""
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    arch = "resnet50" if state["fc.weight"].shape[1] == 2048 else "resnet18"
    model = getattr(torchvision.models, arch)(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    model.load_state_dict(state)
    return model.eval()


MODEL = load_model()
app = FastAPI(title="Food-101 classifier " + str(METRICS.get("student_id", "")))


def predict_image(src):
    """Image path or file object -> (label, confidence). Same preprocessing as the test evaluation."""
    x = torch.from_numpy(eval_image(src).copy()).unsqueeze(0).permute(0, 3, 1, 2).float()
    with torch.inference_mode():
        prob = torch.softmax(MODEL(normalize(x)), dim=1)[0]
    conf, idx = prob.max(0)
    return CLASSES[int(idx)], float(conf)


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in FIELDS}


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    try:
        label, conf = predict_image(image.file)
    except Exception:
        raise HTTPException(status_code=400, detail="could not read the uploaded file as an image")
    return {"label": label, "confidence": round(conf, 4)}


@app.get("/")
def root():
    return {"service": "food101", "endpoints": ["GET /accuracy", "POST /predict (file field 'image')"]}
