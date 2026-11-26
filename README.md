# ♻️ SmartWaste AI — complete ML assignment starter implementation

A runnable end-to-end six-class image-classification application: **cardboard, glass, metal, paper, plastic, trash**. Includes dataset download and split, TensorFlow MobileNetV2 training, evaluation, FastAPI prediction, Streamlit UI, uploads, retraining job, monitoring, Docker Compose, Locust testing, notebook and tests.

> **Important:** The code, tests, and notebook are included, but **the real dataset and pretrained weights must be downloaded and the model must be trained locally**. This ZIP does **not** contain a trained model or validated accuracy results. It is not yet deployed to cloud. See `docs/GRADING_CHECKLIST.md` for what's left to demonstrate.

## Windows local quick start (recommended Python 3.11, 64-bit)

1. Extract the ZIP and open **PowerShell** in the `smartwaste_ai_complete` folder.
2. Install Python 3.11 and verify: `py -3.11 --version`. Git is optional; Docker Desktop is required only later.
3. Create/activate a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use Command Prompt: `.venv\Scripts\activate.bat`, or call `.venv\Scripts\python.exe` directly.
4. Install packages (TensorFlow is large and needs internet):

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   python -m scripts.check_setup
   python -m pytest -q
   ```

5. Download **TrashNet** resized images (~41 MB), split reproducibly (70/15/15), and save to `data/`:

   ```powershell
   python -m scripts.download_dataset
   ```

   Official source: https://github.com/garythung/trashnet (dataset contains 6 classes). If automatic download is blocked, download `data/dataset-resized.zip` from that repository and follow `docs/DATASET_MANUAL.md`.
6. Train a real model (initial run downloads MobileNetV2 weights):

   ```powershell
   python -m src.train --epochs 8
   ```

   Wait for final output with `models/smartwaste_model.keras` (plus optional `.h5` export) and accuracy, loss, precision, recall and F1. **Do not expect any fixed accuracy; collect your actual results.** CPU training can be slow.
7. **Terminal A** — Start prediction backend:

   ```powershell
   uvicorn main:app --reload
   ```

   Open http://127.0.0.1:8000/docs and http://127.0.0.1:8000/health .
8. **Terminal B** — Start user interface (activate `.venv` in this terminal as well):

   ```powershell
   streamlit run app.py
   ```

   Open http://localhost:8501 and test the **Predict**, **Dashboard**, **Upload & Retrain**, and **Model Insights** pages.
9. In **Upload & Retrain**, enter local admin key `local-demo-key`, select correct label, upload actual photos, click **Save images** and then **Start retraining**. Check **Refresh status**. A candidate with worse validation F1 is rejected. The web API continues serving the baseline model while the retraining job is running.
10. Start notebook: `jupyter notebook notebook/smartwaste_ai.ipynb`. Run cells sequentially to generate visualizations and demonstrate the model and evaluation. Notebook runs best after baseline training.

## API endpoints

| Endpoint | Method | Description |
| --- | --- | --- |
| `/health` | GET | Status / uptime |
| `/status` | GET | Request stats, training job, model metadata |
| `/predict` | POST | Multipart `file` image for prediction |
| `/upload-training` | POST | Multipart `label` + repeated `files`; requires `X-Admin-Key` |
| `/retrain?epochs=4` | POST | Launch background retraining; requires `X-Admin-Key` |
| `/docs` | GET | Interactive Swagger UI |

API file uploads max 8MB/image; 40 images per upload call. Only upload labeled, trusted content. For a real public deployment, add authenticated user accounts, rate limits, hardened upload storage and asynchronous job orchestration instead of this local demonstration backend.

## Docker (after model training)

```powershell
docker compose up --build
```

API: http://localhost:8000 . Streamlit: http://localhost:8501 . Model/data/results folders are mounted from your computer. The Dockerfile uses CPU TensorFlow; ensure sufficient RAM. **Do not expose the default demo key on the public internet**; set `SMARTWASTE_ADMIN_KEY` to a strong secret before running an externally accessible service.

For multiple containers, use a separate load-balanced deployment (Kubernetes, Docker Swarm, or reverse proxy with multiple API replicas). `docker compose up --scale api=3` **alone won't work here** because the starter Compose file publishes port 8000 for its API service. See `docs/LOAD_TEST.md` for a runnable Nginx-based three-replica example and measurement plan.

## Project organization

- `src/preprocessing.py` — file validation and model input
- `src/model.py` — pretrained MobileNetV2 + regularization + augmentation
- `src/train.py` — dataset reading, early stopping, LR scheduling, training, metrics and model saving
- `src/prediction.py` — prediction function
- `src/retraining.py` — integrate new labeled images, train candidate and compare before promotion
- `scripts/download_dataset.py` — acquire and split TrashNet once
- `main.py` — Python FastAPI backend
- `app.py` — Streamlit GUI with analytics and retraining
- `locustfile.py` — Locust simulation
- `notebook/smartwaste_ai.ipynb` — data preprocessing and 3 feature insights, evaluation and predictions
- `results/` — generated evaluations and charts
- `models/` — generated trained model + metadata
- `docs/` — step-by-step demonstration and rubric checklist

## Evaluation and limitations

Model optimization: pretrained MobileNetV2 transfer learning, dropout, augmentation, Adam, early stopping, learning-rate reduction. Metrics: test accuracy, loss, macro precision, recall, F1 and confusion matrix; validation F1 is used for candidate promotion. Data are randomly split by image (fixed seed); this prevents exact filename overlap but not necessarily near-duplicate / source-domain leakage. A realistic external dataset would make for stronger evaluation.

Model confidence is a neural-network score, not a calibrated probability. Uploaded images must have correct class labels for retraining. Bulk retraining in this demonstration runs in a Python background thread and writes local files; a production service requires a queue, object storage, persistent job state and security hardening.

## Attribution

TrashNet: Gary Thung and Mindy Yang, https://github.com/garythung/trashnet . Review the dataset's permissions and third-party media requirements before public redistribution. Dataset is downloaded by the user, not redistributed in this ZIP.

## Submission

Read `docs/GRADING_CHECKLIST.md` and `docs/VIDEO_SCRIPT.md`. Record the real operation of predictions and retraining **with camera on and clear audio**. Include hosted app URL if available, Locust test screenshots/results, repo URL, installation steps, notebook and trained model where file size permits. **Grade is not guaranteed.**
