# PDC Assignment 2 - FA23-BCS-012

Food-101 image classifier (ResNet-50) trained on Kaggle with GPU T4 x2, served from a Docker
container on AWS EC2, and retrained and redeployed by a Jenkins Freestyle job whenever a data
batch is pushed to `data/`.

| | |
|---|---|
| Web app | http://54.206.101.22:5000 (`GET /accuracy`, `POST /predict`) |
| Jenkins | http://54.206.101.22:8080 (anonymous read access) |
| Docker Hub | `ahsanalietr/fa23-bcs-012-food101` (`latest` and `build-N` tags) |
| Kaggle kernel | `ahsanetr/fa23-bcs-012-food101-train` |

## Layout

| Path | Purpose |
|------|---------|
| `config/FA23-BCS-012.json` | Personal config (seed and split fractions) |
| `split.py` | Instructor's split script (Appendix A, unchanged) |
| `data/` | Data batches (`batch_NN.csv`, columns `image_id,label`) |
| `kaggle/train.py` | Training / retraining script, run as a Kaggle script kernel |
| `kaggle/kernel-metadata.json` | Kaggle kernel settings (GPU, internet, dataset sources) |
| `app/` | FastAPI web app |
| `Dockerfile` | CPU-only image for the web app |

## Split

    python split.py config/FA23-BCS-012.json <food-101 folder with meta/ and images/> .

gives `train.txt` (70,700 images) and `test.txt` (20,200 images). The Food-101 images stay on
Kaggle; `kaggle/train.py` rebuilds the same split there from the same seed.

## Training (`kaggle/train.py`)

- Both T4 GPUs are used with DistributedDataParallel (one process per GPU, 128 images per GPU
  per step) and mixed precision. The GPU count is printed at the top of the kernel log.
- First run (no `model.pt` in the checkpoint dataset): ImageNet-pretrained ResNet-50, all of
  `train.txt`, 16-20 epochs.
- Later runs: load `model.pt`, 5 epochs on the new batch rows (class taken from the `label`
  column) plus 30,000 random `train.txt` images.
- Accuracy is top-1 on `test.txt`, with the same preprocessing the web app uses
  (`app/preprocess.py`). Test images are never used for training.
- Outputs: `model.pt` and `metrics.json`.

## Web app

    GET  /accuracy -> {"accuracy": ..., "model_version": ..., "trained_on_batch": ...,
                       "gpus": ..., "train_minutes": ..., "student_id": "FA23-BCS-012"}
    POST /predict  -> multipart form, file field "image" -> {"label": ..., "confidence": ...}

The values of `/accuracy` are read from the `metrics.json` that is packaged into the image
together with `model.pt`.

    docker run -d --restart always --name food101 -p 5000:8000 ahsanalietr/fa23-bcs-012-food101:latest
    curl http://localhost:5000/accuracy
    curl -F "image=@some_food.jpg" http://localhost:5000/predict

## Pipeline (Jenkins Freestyle job, Execute shell)

1. Find the `data/batch_*.csv` that the latest commit added or changed; stop if there is none.
2. Upload it as a new version of the private Kaggle dataset `ahsanetr/fa23-bcs-012-batches`
   and wait until it is ready.
3. `kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4` (GPU T4 x2).
4. Poll `kaggle kernels status` every 3 minutes; keep waiting while the run is queued or
   running, fail the build only if Kaggle reports an error.
5. Download `model.pt` and `metrics.json` with `kaggle kernels output`.
6. Gate: compare the new accuracy with `curl http://localhost:5000/accuracy` (0 if the app is down).
   - Better: upload `model.pt` + `metrics.json` to `ahsanetr/fa23-bcs-012-checkpoint`, build the
     image, push `:latest` and `:build-$BUILD_NUMBER`, replace the container, print `model deployed`.
   - Not better: print `model rejected` and finish successfully without deploying.

Kaggle and Docker Hub credentials are stored in Jenkins Credentials and never appear in this repository.
