# Sign Language Recognition System

Course project 6, AI Platforms Projects, Alexandria National University.
Team: Fares Ahmed, Abuallah Abaas, Ali Alaa.

> **Scope:** this system recognizes ONLY 24 static ASL fingerspelling letters (A-Y, without J and Z).
> It is NOT a sign-language translator. It is a student prototype and can be wrong or give no answer.

## What it does

An image or webcam frame goes through MediaPipe Hand Landmarker (21 hand points), the points are
normalized, and a small neural network (MLP) returns a letter with a confidence. The service answers
one of three ways: `ok` (a letter, confidence at least 0.9), `uncertain` (hand found, no letter) or
`no_hand`. A web page sends webcam frames and keeps a majority vote over the last 7 frames
(a letter needs 5 votes) to stop flicker.

Two CNNs and MobileNetV2 were also trained on 28x28 images (Sign Language MNIST) as course baselines.

## Results in one table

All figures come from this project's own runs. Details, limits and the leakage story are in the project report.

| Model | Test data | Accuracy | Macro F1 |
|---|---|---|---|
| Landmark MLP (deployed) | ASL Alphabet test blocks, images where a hand was found (9,021) | 0.9655 | 0.9619 |
| Advanced CNN | Kaggle test file (7,172) | 0.9923 | 0.9922 |
| MobileNetV2 | Kaggle test file | 0.9749 | 0.9745 |
| Baseline CNN | Kaggle test file | 0.8592 | 0.8520 |

- MediaPipe found a hand in only 67.1% of the MLP's test images, so 64.8% of all its test images were classified correctly.
- None of these test sets is signer-independent (neither dataset has signer IDs). The test on new, consenting people is reported separately in the project report.
- In 64 informal live trials by one person, the page confirmed the right letter 22 times, a wrong letter 4 times and no letter 38 times.
- The models use different datasets and counting rules, so the rows are not comparable with each other.

## Requirements

- Python 3.11 (TensorFlow did not install on Python 3.15). Developed and tested on Windows with Python 3.11.9.
- A webcam for the live page.

## Setup

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If `requirements.txt` fails on lines for Windows-only packages when you use another system, remove those lines.

### Data (not included in the repository)

Download both datasets manually from Kaggle and unzip them into `data/raw/`:

| Dataset | Licence (as shown on Kaggle) | Expected files |
|---|---|---|
| Sign Language MNIST (datamunge/sign-language-mnist) | CC0: Public Domain | `data/raw/sign_mnist_train.csv`, `sign_mnist_test.csv` (sub-folders are fine) |
| ASL Alphabet (grassknoted/asl-alphabet) | GPL 2 (used only for this course project, not redistributed) | `data/raw/asl_alphabet_train/asl_alphabet_train/<letter>/<letter><n>.jpg` |

The MediaPipe model file `hand_landmarker.task` is downloaded automatically into `models/` on first use.

## Run the app

```powershell
.venv\Scripts\Activate.ps1
uvicorn api.main:app --port 8000
```

Wait for "Application startup complete" (10 to 20 seconds), then open `http://127.0.0.1:8000/`
(use exactly this address; the camera does not start from other addresses). The interactive API page is at `/docs`.

## API

| Endpoint | Purpose |
|---|---|
| `POST /predict` | One image (JPEG, PNG or WebP, up to 5 MB). Optional form field `session_id` turns on the 5-of-7 vote. |
| `GET /health` | Model name, threshold, scope statement |
| `GET /vocabulary` | The 24 supported letters and what is not supported |
| `POST /feedback` | Consent-based feedback (letters only) |
| `GET /monitoring` | Aggregated counts, confidence, timings, alerts, feedback summary |

Example request (PowerShell):

```powershell
curl.exe -F "file=@data/raw/asl_alphabet_train/asl_alphabet_train/A/A1300.jpg" http://127.0.0.1:8000/predict
```

Example response (from our own run; timings vary):

```json
{"status":"ok","sign":"A","confidence":0.9985,
 "top3":[{"sign":"A","confidence":0.9985},{"sign":"T","confidence":0.0008},{"sign":"Y","confidence":0.0005}],
 "handedness":"Right",
 "latency_ms":{"mediapipe_ms":19.51,"model_ms":1.46,"total_ms":20.97},
 "stable_sign":null,"stable_votes":null,"stable_window":null,
 "run_name":"mlp_h512-256_d0.3_lr0.0003","threshold":0.9,"server_ms":21.3}
```

When no hand is found, `status` is `no_hand` and `sign` is `null`. When confidence is below 0.9, `status` is `uncertain` and `sign` is `null`.

## Tests

```powershell
python -m pytest
```

26 tests (stabilizer, API, monitoring and feedback, preprocessing). They check behaviour, not accuracy.

## Reproduce the results (in this order)

Training uses a fixed seed. Some steps take a long time (the landmark cache runs MediaPipe on 72,000 images).

```powershell
# 1. Data checks and exploration
python -m src.eda
python -m src.near_duplicates
python -m src.splits
python -m src.inspect_asl

# 2. Sign Language MNIST: near-duplicate grouped split (rule: highest threshold without a giant group -> 20)
python -m src.make_grouped_split --thresh 10
python -m src.make_grouped_split --thresh 15
python -m src.make_grouped_split --thresh 20
python -m src.val_leak_check --train train_grouped_t20.npz --val val_grouped_t20.npz

# 3. ASL Alphabet: landmark cache and block split
python -m src.build_landmark_cache
python -m src.make_block_split

# 4. Training and tuning (validation data only)
python -m src.train --model cnn_baseline --epochs 30 --split-version grouped_t20 --run-name cnn_baseline_v3
python -m src.tune --which mlp
python -m src.tune --which cnn
python -m src.train_mobilenet --run-name mobilenet_v1
python -m src.tuning_summary

# 5. Validation evaluation of the selected models and the confidence threshold
python -m src.evaluate --run-name mlp_h512-256_d0.3_lr0.0003 --model landmark_mlp
python -m src.evaluate --run-name cnnadv_d0.5_lr0.0003_t20 --model cnn_advanced --split-version grouped_t20
python -m src.choose_threshold

# 6. FINAL test: run ONCE (it writes reports/final_test/LOCK.txt and refuses a second run)
python -m src.final_test

# 7. Latency and model registration
python -m src.benchmark --runs cnn_advanced_v3 landmark_mlp_v1
python -m mlops.mlflow_setup
```

Earlier runs `*_v1` and `*_v2` used leaky validation splits. They stay in MLflow as the record of the problem
and are not needed to reproduce the final results. `src/build_landmark_dataset.py` belongs to the first,
replaced block split.

View experiments and the model registry: `mlflow ui --backend-store-uri sqlite:///mlflow.db`, then `http://127.0.0.1:5000`.

## Repository layout

```
src/        config, data, preprocessing (shared by training and inference), landmarks, models,
            train, tune, evaluate, final_test, inference, stabilizer, splits and checks
api/        FastAPI service (main.py, schemas.py)
web/        webcam page (index.html, app.js, style.css)
mlops/      monitor, feedback_store, mlflow_setup, rollback, diversity_check, plans
tests/      pytest tests
reports/    figures, evaluation results, version records, privacy policy, vocabulary
data/       raw and processed data, consent form (data folders are not committed)
```

## Privacy and consent

- Camera frames are processed in memory and never saved.
- Monitoring logs hold numbers only (no images, landmarks, session IDs or addresses).
- Feedback needs a ticked consent box and stores only letters.
- New people are recorded only after signing `data/consent_form.md`; by default only landmark numbers are stored (never faces or video). Recordings stay in `data/consented_recordings/`, which is git-ignored.
- Policy: `reports/privacy_policy.md`. Retraining and rollback: `mlops/retraining_plan.md`, `mlops/rollback_plan.md`.

## Known limits

- No signer IDs in either dataset; no test result here measures performance on unseen people.
- Landmark results hold only where MediaPipe finds a hand (it missed a hand in about a third of the test images).
- Not trained or tested on mirrored hands: the left hand gave no correct letters in our informal trials.
- Live results are much lower than offline test figures; dim light, a distance of about 100 cm and fast signing gave no confirmed letters.
- Not evaluated with deaf users. The Dockerfile is provided but was not built or tested.
