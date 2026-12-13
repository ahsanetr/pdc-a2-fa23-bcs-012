"""Image preprocessing for /predict. The block below is an identical copy of the one in
kaggle/train.py, so the app sees images exactly as the test evaluation did."""
import numpy as np
import torch
from PIL import Image

# ==== SHARED PREPROCESSING (identical copy in app/preprocess.py) ====
RESIZE, CROP = 256, 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def eval_image(src):
    """Image path or file object -> uint8 array (224, 224, 3).

    Short side resized to 256 (bilinear), then centre crop 224."""
    im = Image.open(src)
    im.draft("RGB", (RESIZE, RESIZE))
    im = im.convert("RGB")
    w, h = im.size
    s = RESIZE / min(w, h)
    im = im.resize((max(RESIZE, round(w * s)), max(RESIZE, round(h * s))), Image.BILINEAR)
    w, h = im.size
    l, t = (w - CROP) // 2, (h - CROP) // 2
    return np.asarray(im.crop((l, t, l + CROP, t + CROP)), dtype=np.uint8)


def normalize(x):
    """Float tensor (B, 3, H, W) with values 0..255 -> ImageNet-normalised tensor."""
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x / 255.0 - mean) / std
# ==== END SHARED PREPROCESSING ====
