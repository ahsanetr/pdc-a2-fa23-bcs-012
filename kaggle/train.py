"""Food-101 training / retraining for PDC Assignment 2 (FA23-BCS-012).

Runs as a Kaggle script kernel on GPU T4 x2.

Modes (MODE below, or env A2_MODE):
  auto    - first run if the checkpoint dataset has no model.pt, otherwise retrain
  first   - ImageNet-pretrained ResNet-50, all of train.txt, 15-20 epochs
  retrain - load model.pt, 5 epochs on the new batch + 30,000 random train.txt images
  timing  - time one epoch on 1 GPU and on 2 GPUs (for the report), no model saved

Outputs in /kaggle/working: model.pt (plain state_dict) and metrics.json
(timing mode: only timing.json).

Parallel design
  * Both GPUs are used with DistributedDataParallel: one process per GPU, started with
    torch.multiprocessing.spawn, 128 images per GPU per step, mixed precision (AMP).
  * Every image is decoded once and stored as uint8 in a memory-mapped file under /tmp.
    Reading the dataset is I/O bound, so each of the 4 loader processes reads with 16 threads.
  * Random crop / flip / normalisation run on the GPUs.
"""
import csv
import json
import math
import os
import random
import shutil
import socket
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset

T0 = time.time()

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


# ---- personal settings (same values as config/FA23-BCS-012.json) ------------
STUDENT_ID = "FA23-BCS-012"
SEED = 1567891945
TRAIN_FRAC = 0.70
TEST_FRAC = 0.20

# ---- run settings ------------------------------------------------------------
MODE = os.environ.get("A2_MODE", "auto")
INPUT = Path(os.environ.get("A2_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("A2_WORK", "/kaggle/working"))
CACHE_DIR = Path(os.environ.get("A2_CACHE_DIR", "/tmp/a2_cache"))   # never in /kaggle/working
ARCH = os.environ.get("A2_ARCH", "resnet50")
PRETRAINED = os.environ.get("A2_PRETRAINED", "1") == "1"
GPU_BATCH = int(os.environ.get("A2_BATCH", "128"))           # images per GPU per step
FORCE_WORLD = int(os.environ.get("A2_WORLD", "0"))           # local tests: processes on CPU
TRAIN_CACHE_SIZES = [224, 192, 176]          # stored training image size, first one that fits /tmp
FINAL_RES = CROP                             # the last epochs always train at 224 px
CACHE_PROCS = os.cpu_count() or 2            # loader processes while caching
CACHE_THREADS = int(os.environ.get("A2_CACHE_THREADS", "16"))   # reader threads per process (I/O bound)

FIRST_EPOCHS = int(os.environ.get("A2_EPOCHS", "16"))        # brief: 15-20
FIRST_EPOCHS_MAX = max(FIRST_EPOCHS, 20)
FIRST_TARGET_MIN = float(os.environ.get("A2_TARGET_MIN", "60"))   # wanted 50-70, graded 30-90
FIRST_RES = [144, 160, 176, 192, 208, 224]
REQUIRE_GPUS = int(os.environ.get("A2_REQUIRE_GPUS", "2"))   # first run must see T4 x2

RETRAIN_EPOCHS = int(os.environ.get("A2_RETRAIN_EPOCHS", "5"))
RETRAIN_SAMPLE = int(os.environ.get("A2_RETRAIN_SAMPLE", "30000"))
RETRAIN_TARGET_MIN = float(os.environ.get("A2_RETRAIN_TARGET_MIN", "13"))   # limit ~15 min
RETRAIN_RES = [160, 176, 192, 208, 224]

TIMING_RES = 224
TIMING_COUNTS = [int(c) for c in os.environ.get("A2_TIMING_COUNTS", "1,2").split(",")]   # GPUs per timed epoch
TIMING_STEPS = int(os.environ.get("A2_TIMING_STEPS", "0"))      # 0 = one full epoch
TIMING_IMAGES = int(os.environ.get("A2_TIMING_IMAGES", "0"))    # 0 = all of train.txt

PARTS = []                                   # (name, seconds) for the time summary


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.2f} min] {msg}", flush=True)


def part(name, started):
    PARTS.append((name, time.time() - started))


# ---- split: same logic as split.py in the repository root --------------------
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):                 # all 1000 images per class
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)       # stratified, deterministic
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


# ---- locating the datasets under /kaggle/input --------------------------------
def find_inputs(root):
    """Return (food_root, model_pt, batch_csvs, run_info) found below root."""
    food, model_pt, batches, run_info = None, None, [], None
    for d, dirs, files in os.walk(root):
        if food is None and "images" in dirs and os.path.isfile(os.path.join(d, "meta", "classes.txt")):
            food = Path(d)
        dirs[:] = sorted(x for x in dirs if x != "images")   # never walk 101,000 images
        for f in sorted(files):
            p = Path(d) / f
            if f == "model.pt" and model_pt is None:
                model_pt = p
            elif f == "run_info.json" and run_info is None:
                run_info = p
            elif f.startswith("batch_") and f.endswith(".csv"):
                batches.append(p)
    return food, model_pt, batches, run_info


def read_batch(path, class_to_idx, test_ids):
    """Rows of a batch file as (image_id, class index). The class comes from the label column."""
    rows, skipped_test, skipped_bad = [], 0, 0
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            iid = (r.get("image_id") or "").strip()
            lab = (r.get("label") or "").strip()
            if iid in test_ids:
                skipped_test += 1                              # never train on test images
            elif not iid or lab not in class_to_idx:
                skipped_bad += 1
            else:
                rows.append((iid, class_to_idx[lab]))
    log(f"batch {path.name}: {len(rows)} usable rows, "
        f"{skipped_test} skipped (in test.txt), {skipped_bad} skipped (bad id/label)")
    return rows


# ---- one-time decode into a uint8 cache ---------------------------------------
def train_image(path, size):
    """Training image: short side resized to `size`, centre crop size x size (augmented later on GPU)."""
    im = Image.open(path)
    im.draft("RGB", (size, size))                              # reduced-size JPEG decode where possible
    im = im.convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    im = im.resize((nw, nh), Image.BILINEAR)
    l, t = (nw - size) // 2, (nh - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)


class ChunkSet(Dataset):
    """One item = 64 decoded images, read by a thread pool (file reads are the slow part).

    size=None: test images through eval_image (the app's preprocessing)."""

    def __init__(self, paths, size, chunk=64):
        self.chunks = [paths[i:i + chunk] for i in range(0, len(paths), chunk)]
        self.size, self.pool = size, None

    def __len__(self):
        return len(self.chunks)

    def one(self, path):
        try:
            return eval_image(path) if self.size is None else train_image(path, self.size)
        except Exception as e:                                 # unreadable image: keep going
            print(f"WARNING cannot read {path}: {e}", flush=True)
            return None

    def __getitem__(self, i):
        if self.pool is None:
            self.pool = ThreadPoolExecutor(CACHE_THREADS)
        arrays = list(self.pool.map(self.one, self.chunks[i]))
        s = self.size or CROP
        bad = sum(a is None for a in arrays)
        arrays = [np.zeros((s, s, 3), np.uint8) if a is None else a for a in arrays]
        return torch.from_numpy(np.stack(arrays)), bad


def pick_train_size(n_train, n_test, sizes):
    """Largest stored training size whose cache (train + test) fits on the /tmp disk."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(CACHE_DIR).free
    for size in sizes:
        need = n_train * size * size * 3 + n_test * CROP * CROP * 3 + (1 << 30)
        if free > need:
            log(f"cache: {CACHE_DIR}, training images stored at {size}x{size} "
                f"({need / 2**30:.1f} GB needed, {free / 2**30:.1f} GB free)")
            return size
    raise SystemExit(f"ERROR: not enough free space in {CACHE_DIR} for the image cache "
                     f"({free / 2**30:.1f} GB free)")


def build_cache(name, paths, size):
    started = time.time()
    s = size or CROP
    path = CACHE_DIR / f"{name}.npy"
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(paths), s, s, 3))
    loader = DataLoader(ChunkSet(paths, size), batch_size=None, shuffle=False, num_workers=CACHE_PROCS)
    i, bad, next_print = 0, 0, 10000
    for x, b in loader:
        mm[i:i + len(x)] = x.numpy()
        i += len(x)
        bad += int(b)
        if i >= next_print:
            log(f"  cache {name}: {i}/{len(paths)} ({i / (time.time() - started):.0f} img/s)")
            next_print += 10000
    mm.flush()
    del mm
    dt = time.time() - started
    log(f"cache {name}: {len(paths)} images in {dt:.0f} s ({len(paths) / dt:.0f} img/s), {bad} unreadable")
    part(f"cache {name} images", started)
    return path


class BatchReader(Dataset):
    """Each item is one whole mini-batch read from the cache."""

    def __init__(self, path, labels, batches):
        self.path, self.labels, self.batches, self.mm = str(path), labels, batches, None

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        if self.mm is None:
            self.mm = np.load(self.path, mmap_mode="r")
        idx = np.sort(self.batches[i])
        return torch.from_numpy(self.mm[idx]), torch.from_numpy(self.labels[idx])


def batch_loader(path, labels, batches, workers):
    return DataLoader(BatchReader(path, labels, batches), batch_size=None, shuffle=False,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      prefetch_factor=4 if workers else None)


# ---- model: augmentation + normalisation + network, all on the GPU ------------
class Net(nn.Module):
    """Takes uint8 images (B, S, S, 3) on the device.

    self.net is a plain torchvision model; its state_dict is what goes into model.pt."""

    def __init__(self, arch, n_classes, pretrained):
        super().__init__()
        weights = "IMAGENET1K_V2" if arch == "resnet50" else "DEFAULT"
        self.net = getattr(torchvision.models, arch)(weights=weights if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, n_classes)

    def forward(self, x, res):
        x = x.permute(0, 3, 1, 2).float()
        if self.training:                                      # random resized crop + flip -> res x res
            b, dev = x.shape[0], x.device
            area = torch.empty(b, device=dev).uniform_(0.30, 1.0)
            ratio = torch.exp(torch.empty(b, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3)))
            w = torch.sqrt(area * ratio).clamp(max=1.0)
            h = torch.sqrt(area / ratio).clamp(max=1.0)
            cx = (torch.rand(b, device=dev) * 2 - 1) * (1 - w)
            cy = (torch.rand(b, device=dev) * 2 - 1) * (1 - h)
            flip = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
            theta = torch.zeros(b, 2, 3, device=dev)
            theta[:, 0, 0], theta[:, 0, 2] = w * flip, cx
            theta[:, 1, 1], theta[:, 1, 2] = h, cy
            grid = F.affine_grid(theta, (b, 3, res, res), align_corners=False)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        # evaluation: images are already eval_image() output, nothing else is done to them
        x = normalize(x).contiguous(memory_format=torch.channels_last)
        # AMP for training; evaluation runs in float32 like the app does on the CPU
        with torch.autocast(device_type=x.device.type, enabled=x.is_cuda and self.training):
            return self.net(x).float()


def cosine_factor(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return 0.1 + 0.9 * step / max(warmup_steps, 1)
    p = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))


# ---- one training process per GPU ----------------------------------------------
def worker(rank, cfg_path):
    """Runs on GPU `rank`. With 2 GPUs there are two of these, kept in step by DDP."""
    global T0
    cfg = json.loads(Path(cfg_path).read_text())
    T0 = cfg["t0"]
    world, cuda, dist = cfg["world"], torch.cuda.is_available(), torch.distributed
    torch.backends.cudnn.benchmark = True
    if cuda:
        torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if world > 1:
        os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(cfg["port"])
        dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=world)
    log(f"worker {rank}/{world} on {torch.cuda.get_device_name(rank) if cuda else 'CPU'}")

    def from_rank0(values):
        """Values decided by rank 0, made known to every rank."""
        if world == 1:
            return values
        t = torch.tensor(values if rank == 0 else [0.0] * len(values), dtype=torch.float64, device=dev)
        dist.all_reduce(t)
        return t.tolist()

    def total(values):
        """Sum of per-rank numbers over all ranks."""
        t = torch.tensor(values, dtype=torch.float64, device=dev)
        if world > 1:
            dist.all_reduce(t)
        return t.tolist()

    torch.manual_seed(cfg["seed"])                             # identical initial weights on every rank
    net = Net(cfg["arch"], cfg["n_classes"], cfg["pretrained"] and not cfg.get("state"))
    if cfg.get("state"):
        net.net.load_state_dict(torch.load(cfg["state"], map_location="cpu", weights_only=True))
    net = net.to(dev).to(memory_format=torch.channels_last)
    model = net
    if world > 1:
        model = nn.parallel.DistributedDataParallel(net, device_ids=[rank] if cuda else None)
    torch.manual_seed(cfg["seed"] + 1 + rank)                  # different augmentation per rank

    scale = cfg["batch"] * world / 256                         # learning rates are given for 256 images/step
    head = list(net.net.fc.parameters())
    head_ids = {id(p) for p in head}
    body = [p for p in net.net.parameters() if id(p) not in head_ids]
    opt = torch.optim.SGD([{"params": body, "base_lr": cfg["backbone_lr"] * scale},
                           {"params": head, "base_lr": cfg["head_lr"] * scale}],
                          lr=0.0, momentum=0.9, nesterov=True, weight_decay=5e-5)
    scaler = torch.amp.GradScaler(dev.type, enabled=cuda)      # AMP
    crit = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    labels = np.load(cfg["train_labels"])
    n, batch = len(labels), cfg["batch"]
    steps_per_epoch = max((n // world) // batch, 1)
    loader_workers = 1 if world > 1 else 2

    def train_epoch(epoch, res, lr_plan, step, max_steps=None):
        """One epoch on this rank's share of the images. lr_plan = (total steps, warm-up steps) or None."""
        order = np.random.default_rng(cfg["seed"] + epoch).permutation(n)   # same order on every rank
        mine = order[rank::world][:max(n // world, 1)]
        batches = [mine[i * batch:(i + 1) * batch] for i in range(steps_per_epoch)]
        if max_steps:
            batches = batches[:max_steps]
        model.train()
        loss_sum, correct = torch.zeros((), device=dev), torch.zeros((), device=dev)
        seen, wait, t = 0, 0.0, time.time()
        for x, y in batch_loader(cfg["train_cache"], labels, batches, loader_workers):
            wait += time.time() - t
            f = cosine_factor(step, *lr_plan) if lr_plan else 1.0
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * f
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            out = model(x, res)
            loss = crit(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach() * len(y)
            correct += (out.argmax(1) == y).sum()
            seen += len(y)
            step += 1
            t = time.time()
        loss_all, correct_all, seen_all = total([loss_sum.item(), correct.item(), seen])   # also waits for the GPUs
        return loss_all / max(seen_all, 1), correct_all / max(seen_all, 1), int(seen_all), wait, step

    result = {"parts": []}

    if cfg["mode"] == "timing":
        train_epoch(0, cfg["res"], None, 0, max_steps=10)       # warm-up (cuDNN autotune), not timed
        t = time.time()
        _, _, seen, wait, _ = train_epoch(1, cfg["res"], None, 0, max_steps=cfg.get("max_steps") or None)
        dt = time.time() - t
        result.update(images=seen, seconds=round(dt, 1), data_wait_seconds=round(wait, 1))
    else:
        started = time.time()
        epochs, res, step, epoch, sec_per_px = cfg["epochs"], cfg["start_res"], 0, 0, None
        final_epochs, options, target_s = cfg["final_epochs"], cfg["options"], cfg["target_min"] * 60
        warmup_steps = int(cfg["warmup_epochs"] * steps_per_epoch)
        while epoch < epochs:
            if epochs - epoch <= final_epochs:
                res = FINAL_RES                                 # the last epochs are always at 224 px
            t = time.time()
            loss, acc, seen, wait, step = train_epoch(epoch, res, (epochs * steps_per_epoch, warmup_steps), step)
            dt = time.time() - t
            if rank == 0:
                log(f"epoch {epoch + 1:2d}/{epochs}  res {res}  loss {loss:.4f}  train-acc {acc:.4f}  "
                    f"time {dt:6.1f} s (data-wait {wait:.0f} s)  {seen / dt:5.0f} img/s  "
                    f"lr {opt.param_groups[0]['lr']:.5f}")
                # Rank 0 plans the rest: number of epochs, and the largest resolution that still
                # lets the whole run finish near the target time.
                sec_per_px = dt / (res * res)
                full = sec_per_px * FINAL_RES ** 2
                if epoch == 0 and cfg.get("grow_to"):
                    used = (time.time() - T0) + cfg["reserve_s"]
                    while epochs < cfg["grow_to"] and used + full * (epochs - 1) < 0.85 * target_s:
                        epochs += 1
                    log(f"about {full:.0f} s per epoch at 224 px -> {epochs} epochs")
                remaining = epochs - epoch - 1
                if remaining > final_epochs:
                    left = target_s - (time.time() - T0) - cfg["reserve_s"] - final_epochs * full
                    per_epoch = left / (remaining - final_epochs)
                    fitting = [r for r in options if sec_per_px * r * r <= per_epoch]
                    res = fitting[-1] if fitting else options[0]
            res, epochs = (int(v) for v in from_rank0([res, epochs]))
            epoch += 1
        if rank == 0:
            result["parts"].append([f"training ({epochs} epochs, {world} GPU)", time.time() - started])

        # ---- test evaluation: both GPUs, exactly the weights that are saved ----
        started = time.time()
        if world > 1:
            for b in net.buffers():                             # BatchNorm statistics of rank 0 everywhere
                dist.broadcast(b, src=0)
        test_labels = np.load(cfg["test_labels"])
        mine = np.arange(len(test_labels))[rank::world]
        batches = [mine[i:i + 250] for i in range(0, len(mine), 250)]
        net.eval()
        correct = 0
        with torch.no_grad():
            for x, y in batch_loader(cfg["test_cache"], test_labels, batches, loader_workers):
                correct += (net(x.to(dev, non_blocking=True), CROP).argmax(1).cpu() == y).sum().item()
        correct_all, n_all = total([correct, len(mine)])
        if rank == 0:
            result.update(accuracy=correct_all / n_all, test_images=int(n_all), epochs=epochs)
            result["parts"].append(["test evaluation", time.time() - started])
            started = time.time()
            # net.net is the plain torchvision model (model.module.net under DDP): the keys have no
            # "module." prefix and load on a CPU with torchvision.models.resnet50().
            state = {k: v.detach().cpu() for k, v in net.net.state_dict().items()}
            torch.save(state, Path(cfg["work"]) / "model.pt")
            result["parts"].append(["saving model.pt", time.time() - started])

    if rank == 0:
        Path(cfg["out"]).write_text(json.dumps(result))
    if world > 1:
        dist.destroy_process_group()


def launch(cfg, world):
    """Start `world` training processes (one per GPU) and return rank 0's result."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    out, cfg_path = CACHE_DIR / "result.json", CACHE_DIR / "job.json"
    out.unlink(missing_ok=True)
    cfg = dict(cfg, world=world, port=port, out=str(out), t0=T0, work=str(WORK), arch=ARCH,
               pretrained=PRETRAINED, batch=GPU_BATCH, seed=SEED % (2 ** 31))
    cfg_path.write_text(json.dumps(cfg))
    if world == 1 and not torch.cuda.is_available():
        worker(0, str(cfg_path))                               # plain CPU run (local tests)
    else:
        torch.multiprocessing.spawn(worker, args=(str(cfg_path),), nprocs=world, join=True)
    result = json.loads(out.read_text())
    PARTS.extend((name, seconds) for name, seconds in result["parts"])
    return result


def write_metrics(accuracy, model_version, trained_on_batch, gpus, train_minutes):
    metrics = {"accuracy": round(accuracy, 4), "model_version": model_version,
               "trained_on_batch": trained_on_batch, "gpus": gpus,
               "train_minutes": train_minutes, "student_id": STUDENT_ID}
    (WORK / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"wrote model.pt and metrics.json: {json.dumps(metrics)}")


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    n_gpus = torch.cuda.device_count()
    log(f"GPU count: {n_gpus}")
    log(f"torch {torch.__version__}, torchvision {torchvision.__version__}, {os.cpu_count()} CPU cores")
    world = FORCE_WORLD or max(n_gpus, 1)

    started = time.time()
    food, model_pt, batches, run_info_path = find_inputs(INPUT)
    if food is None:
        raise SystemExit(f"ERROR: no Food-101 folder (meta/classes.txt + images/) below {INPUT}")
    log(f"Food-101 root: {food}")
    log(f"checkpoint: {model_pt}; batch files: {[b.name for b in batches]}; run info: {run_info_path}")

    mode = MODE
    if mode == "auto":
        mode = "retrain" if model_pt is not None else "first"
    log(f"mode: {mode}")
    if mode == "first" and n_gpus < REQUIRE_GPUS:
        raise SystemExit(f"ERROR: first run needs {REQUIRE_GPUS} GPUs but found {n_gpus}. "
                         "Push with --accelerator NvidiaTeslaT4 (GPU T4 x2).")

    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    log(f"split: train={len(train_ids)} test={len(test_ids)} classes={len(classes)}")

    run_info = json.loads(run_info_path.read_text()) if run_info_path else {}
    train_rows = [(i, class_to_idx[i.split("/")[0]]) for i in train_ids]
    job = {"mode": mode, "n_classes": len(classes), "label_smoothing": 0.1}
    if mode == "timing":
        if TIMING_IMAGES:
            train_rows = random.Random(SEED).sample(train_rows, TIMING_IMAGES)
        job.update(backbone_lr=0.01, head_lr=0.05, res=TIMING_RES, max_steps=TIMING_STEPS)
    elif mode == "first":
        job.update(backbone_lr=0.03, head_lr=0.10, epochs=FIRST_EPOCHS, grow_to=FIRST_EPOCHS_MAX,
                   start_res=FIRST_RES[0], options=FIRST_RES, final_epochs=2, warmup_epochs=1,
                   target_min=FIRST_TARGET_MIN, reserve_s=90)
    elif mode == "retrain":
        if model_pt is None:
            raise SystemExit("ERROR: retrain mode but no model.pt in the checkpoint dataset")
        prev_path = model_pt.parent / "metrics.json"
        if not prev_path.is_file():
            raise SystemExit(f"ERROR: {prev_path} is missing; the checkpoint dataset must hold "
                             "model.pt together with its metrics.json")
        prev = json.loads(prev_path.read_text())
        batch = None
        if run_info.get("batch"):
            batch = next((b for b in batches if b.stem == Path(run_info["batch"]).stem), None)
        if batch is None and batches:
            batch = sorted(batches, key=lambda b: b.name)[-1]
        batch_rows = read_batch(batch, class_to_idx, set(test_ids)) if batch else []
        if not batch:
            log("WARNING: no batch file found; retraining on the train.txt sample only")
        batch_name = batch.stem if batch else "none"
        picker = random.Random(f"{SEED}-{batch_name}")
        sample = picker.sample(train_rows, min(RETRAIN_SAMPLE, len(train_rows)))
        in_batch = {i for i, _ in batch_rows}
        train_rows = batch_rows + [r for r in sample if r[0] not in in_batch]   # label column wins
        log(f"retrain data: {len(batch_rows)} rows from {batch_name} + {len(train_rows) - len(batch_rows)} "
            f"random train.txt images")
        job.update(backbone_lr=0.004, head_lr=0.004, epochs=RETRAIN_EPOCHS, start_res=FINAL_RES,
                   options=RETRAIN_RES, final_epochs=1, warmup_epochs=0.5, state=str(model_pt),
                   target_min=RETRAIN_TARGET_MIN, reserve_s=60)
    else:
        raise SystemExit(f"ERROR: unknown mode {mode}")
    if PRETRAINED and mode != "retrain":
        Net(ARCH, len(classes), True)                          # download the ImageNet weights once, here
    part("start-up, finding data, split", started)

    need_test = mode != "timing"
    n_test = len(test_ids) if need_test else 0
    img = lambda i: str(food / "images" / f"{i}.jpg")
    try:
        size = pick_train_size(len(train_rows), n_test, TRAIN_CACHE_SIZES)
        job["train_cache"] = str(build_cache("train", [img(i) for i, _ in train_rows], size))
        job["train_labels"] = str(CACHE_DIR / "train_labels.npy")
        np.save(job["train_labels"], np.array([c for _, c in train_rows], dtype=np.int64))
        if need_test:
            job["test_cache"] = str(build_cache("test", [img(i) for i in test_ids], None))
            job["test_labels"] = str(CACHE_DIR / "test_labels.npy")
            np.save(job["test_labels"], np.array([class_to_idx[i.split("/")[0]] for i in test_ids], dtype=np.int64))

        if mode == "timing":
            timing = {"images": len(train_rows), "batch_per_gpu": GPU_BATCH, "resolution": TIMING_RES,
                      "arch": ARCH, "runs": []}
            for count in [c for c in TIMING_COUNTS if c <= world] or [1]:
                t = time.time()
                r = launch(job, count)
                part(f"timing run on {count} GPU(s), incl. start-up", t)
                rate = r["images"] / r["seconds"]
                timing["runs"].append(dict(gpus=count, **{k: r[k] for k in ("images", "seconds", "data_wait_seconds")}))
                timing[f"epoch_seconds_{count}gpu"] = r["seconds"]
                timing[f"images_per_second_{count}gpu"] = round(rate, 1)
                log(f"TIMING {count} GPU(s): {r['images']} images in {r['seconds']} s = {rate:.0f} img/s "
                    f"(data-wait {r['data_wait_seconds']} s)")
            if "epoch_seconds_1gpu" in timing and "epoch_seconds_2gpu" in timing:
                timing["speedup"] = round(timing["epoch_seconds_1gpu"] / timing["epoch_seconds_2gpu"], 2)
                log(f"TIMING speedup 2 GPUs vs 1 GPU: {timing['speedup']}x")
            (WORK / "timing.json").write_text(json.dumps(timing, indent=2))
        else:
            log(f"{mode}: {len(train_rows)} training images, {world} GPU(s) x {GPU_BATCH} images per step, "
                f"target {job['target_min']:.0f} min in total")
            r = launch(job, world)
            log(f"TEST top-1 accuracy {r['accuracy']:.4f} on {r['test_images']} images")
            minutes = round((time.time() - T0) / 60, 1)        # real wall-clock time of this run
            if mode == "first":
                write_metrics(r["accuracy"], "build-0", "none", gpus=n_gpus, train_minutes=minutes)
            else:
                log(f"previous model: accuracy {prev.get('accuracy')}; this retrain took {minutes} min")
                # gpus and train_minutes always describe the first full run: copied unchanged
                write_metrics(r["accuracy"], run_info.get("model_version", "build-manual"), batch_name,
                              gpus=prev["gpus"], train_minutes=prev["train_minutes"])
    finally:
        shutil.rmtree(CACHE_DIR, ignore_errors=True)            # the cache never outlives the run
    log("TIME per part:")
    for name, seconds in PARTS:
        log(f"  {name:40s} {seconds:8.1f} s  ({seconds / 60:5.1f} min)")
    log(f"  {'TOTAL':40s} {time.time() - T0:8.1f} s  ({(time.time() - T0) / 60:5.1f} min)")
    log(f"files in {WORK}: {sorted(p.name for p in WORK.iterdir())}")
    log("done")


if __name__ == "__main__":
    main()
