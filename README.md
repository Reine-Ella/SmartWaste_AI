#  SmartWaste AI — Intelligent Waste Classification System

**End-to-end image classification | Deep learning | FastAPI | Streamlit | Docker | Load testing | Cloud deployment**

SmartWaste AI is a six-class waste image classifier that combines a TensorFlow model with a FastAPI inference service and a Streamlit web interface. It supports image classification, dataset and model insights, administrator-controlled uploads and retraining, and performance testing with Locust. The frontend and backend have been deployed separately on Railway.

##  Live demo and submission links

| Resource | Link |
| --- | --- |
| **Live Streamlit application** | https://practical-flow-production-8c757f39.up.railway.app/|
| **Live FastAPI documentation** | https://smartwasteai-production.up.railway.app/docs |
| **Backend health check** | https://smartwasteai-production.up.railway.app/health |
| **GitHub repository** | https://github.com/Reine-Ella/SmartWaste_AI |
| **Demonstration video** | https://youtu.be/1oD7yy6J_mI |



## 1. Project objective

Manual waste sorting is time-consuming and can be inconsistent. SmartWaste AI explores how image classification can help identify common waste materials, with an emphasis on a complete machine-learning workflow: data preparation, model training, evaluation, application integration, testing, and deployment.

The model predicts one of six labels:

- `cardboard`
- `glass`
- `metal`
- `paper`
- `plastic`
- `trash`

This is a prototype for demonstration and experimentation, not a substitute for a certified industrial sorting system.

## 2. Main features

- **Dashboard:** Model availability, uptime, prediction/request statistics, and recent latency.
- **Predict:** Upload a JPG or PNG image to receive the predicted category and a model score.
- **Model Insights:** Evaluation metrics, class distribution, brightness, saturation and edge-intensity summaries, confusion matrix, and training curves.
- **Upload & Retrain:** Administrator-protected labeled-image upload and controlled candidate-model retraining.
- **FastAPI:** Documented REST endpoints for health, status, prediction, image upload, and retraining.
- **Docker:** Containerized application with Docker Compose configurations for local execution and load-balanced testing.
- **Locust:** Load tests comparing different concurrent user counts and API replica counts.
- **Railway:** Publicly accessible frontend and backend services.

## 3. Technology stack

| Layer | Technology |
| --- | --- |
| Programming language | Python 3.11 |
| Deep learning | TensorFlow / Keras |
| Model architecture | MobileNetV2 (transfer learning) |
| User interface | Streamlit |
| REST API | FastAPI, Uvicorn |
| Containerization | Docker, Docker Compose |
| Load testing | Locust |
| Reverse proxy for local multi-replica test | Nginx |
| Cloud hosting | Railway |
| Source control | Git and GitHub |
| Analysis | Jupyter Notebook, Matplotlib and related Python tools |

## 4. Dataset and preparation

The project uses the **TrashNet** dataset, attributed to **Gary Thung and Mindy Yang**: [original dataset repository](https://github.com/garythung/trashnet).

The download/preparation script performs a reproducible image-level split of approximately **70% training, 15% validation, and 15% testing**. The dataset consists of **2,527 images** across six categories.

| Class | Training | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Cardboard | 282 | 60 | 61 | 403 |
| Glass | 350 | 75 | 76 | 501 |
| Metal | 287 | 61 | 62 | 410 |
| Paper | 415 | 89 | 90 | 594 |
| Plastic | 337 | 72 | 73 | 482 |
| Trash | 95 | 20 | 22 | 137 |
| **Total** | **1,766** | **377** | **384** | **2,527** |

**Note:** The original class frequencies are imbalanced, especially the smaller `trash` class. The held-out test split should remain isolated from training and retraining. Near-duplicate or domain-related images may still influence real-world generalization.

To download and prepare the dataset locally:

```powershell
python -m scripts.download_dataset
```

The original dataset images are not redistributed through this repository; follow the script and the dataset's usage conditions.

## 5. Model and training

SmartWaste AI uses **MobileNetV2 with transfer learning** to classify images into six categories. The training code includes image preparation/augmentation and model optimization techniques such as dropout, Adam optimization, early stopping, and learning-rate scheduling.

To train locally after downloading the dataset:

```powershell
python -m src.train --epochs 8
```

The saved baseline model is loaded by the FastAPI service for inference. The model score returned for an individual prediction is **not the same thing as test-set accuracy**, and it should not be interpreted as a calibrated probability.

## 6. Evaluation results

The following results are from the baseline held-out test evaluation shown in the application's **Model Insights** section:

| Metric | Result |
| --- | ---: |
| **Accuracy** | **80.2%** |
| Macro precision | 78.5% |
| Macro recall | 77.0% |
| Macro F1-score | 77.5% |

The notebook and `results/` directory include the following artifacts:

| Artifact | Purpose |
| --- | --- |
| `results/baseline_evaluation.json` | Baseline evaluation values |
| `results/dataset_counts.png` | Number of images by class and data split |
| `results/brightness_by_class.png` | Average image brightness by class |
| `results/saturation_by_class.png` | Average color saturation by class |
| `results/edges_by_class.png` | Edge-intensity/texture proxy by class |
| `results/confusion_matrix.png` | Classification errors and correct predictions |
| `results/training_curves.png` | Training/validation accuracy and loss |

**Interpretation:** The model achieves useful proof-of-concept performance, but performance varies by class. Confusion-matrix errors and the small `trash` sample size indicate opportunities for better data coverage and future improvements. Brightness, saturation, and edge intensity are descriptive statistics about the images; they do not establish which features the neural network relies on.

### Sample inference

A demonstrated plastic-bottle image was classified as **PLASTIC** with a **94.2% model score**. This represents the model output for that image, not its overall accuracy.

## 7. Application architecture

```text
Browser
   |
   v
Streamlit frontend (Railway: practical-flow)
   |
   | HTTPS API requests
   v
FastAPI backend (Railway: SmartWaste_AI)
   |
   +--> Image validation and preprocessing
   +--> TensorFlow/Keras model inference
   +--> Status and operational metrics
   +--> Admin-authorized image uploads / candidate retraining
```

The public Streamlit service calls the separately deployed FastAPI service. The frontend displays the uploaded image, prediction result, confidence-style model score, and model insights.

## 8. Run locally (Windows / PowerShell)

### Requirements

- Python **3.11** (64-bit recommended)
- Git (for cloning)
- Internet access to install packages and download the dataset/model weights as necessary
- Docker Desktop (only for Docker-based execution)

Clone and prepare the project:

```powershell
git clone https://github.com/Reine-Ella/SmartWaste_AI.git
cd SmartWaste_AI
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, use a process-scoped execution policy or activate from Command Prompt. Avoid committing virtual-environment directories.

If model weights and dataset files are not present, download the dataset and train the baseline model:

```powershell
python -m scripts.download_dataset
python -m src.train --epochs 8
```

Start the backend in **Terminal A**:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn main:app --reload
```

Start the frontend in **Terminal B**:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Local addresses:

- Streamlit: `http://localhost:8501`
- API documentation: `http://localhost:8000/docs`
- Health endpoint: `http://localhost:8000/health`

Run automated checks:

```powershell
python -m scripts.check_setup
python -m pytest -q
```

Open the notebook:

```powershell
jupyter notebook notebook/smartwaste_ai.ipynb
```

Execute the notebook cells in order to reproduce the analyses and charts after the prerequisite data/model files are available.

## 9. Docker deployment (local)

After preparing the model, run:

```powershell
docker compose up --build
```

The standard Compose configuration serves the backend on port `8000` and Streamlit on port `8501`. It mounts model, data and results directories from the host for local development. For additional API replicas with an Nginx reverse proxy, consult `docker-compose.load.yml` and `docs/LOAD_TEST.md`; the standard Compose configuration is not intended to scale a port-bound API service directly.

## 10. REST API endpoints

| Method | Route | Description |
| --- | --- | --- |
| `GET` | `/health` | Health status, model loaded state, uptime |
| `GET` | `/status` | Operational statistics and model/retraining state |
| `POST` | `/predict` | Predict class from multipart image upload (`file`) |
| `POST` | `/upload-training` | Upload labeled training images (admin-protected) |
| `POST` | `/retrain?epochs=4` | Start candidate retraining (admin-protected) |
| `GET` | `/docs` | Interactive Swagger/OpenAPI documentation |

Admin endpoints require an `X-Admin-Key` header. Configure `SMARTWASTE_ADMIN_KEY` securely in the backend environment; **never commit the secret to Git, place it in this README, or expose it in a demonstration video.**

## 11. Controlled retraining

Administrators can submit verified labeled images to the correct class and request a candidate retraining run. The retraining workflow evaluates a candidate and compares its **validation macro F1-score** with the current model before promotion. A candidate that does not meet the promotion criterion is not automatically activated.

The upload/retraining flow has been tested locally. Cloud retraining was initiated on Railway and shown to process training batches, but it placed substantial load on the limited backend resources, reducing inference responsiveness. **A completed, durable cloud retraining cycle is not claimed.** For the live demonstration, retraining controls are shown without launching a resource-intensive job.

**Deployment limitation:** Container-local downloaded datasets, uploaded images and newly trained model files are not durable across Railway restarts or redeployments unless persistent storage is configured. Reliable production retraining would require persistent object/volume storage and a separate background training worker or job queue.

## 12. Locust performance testing

Locust simulated concurrent calls to `POST /predict`. Five local experiments compared request latency, throughput, and failures at different user levels and API replica counts.

| Experiment | Simulated users | API containers | Requests | Failed | Avg. response (ms) | P95 (ms) | Avg. RPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10 | 1 | 276 | 0 | 2,310 | 5,300 | 2.27 |
| 2 | 50 | 1 | 416 | 0 | 7,852 | 25,000 | 3.47 |
| 3 | 100 | 1 | 353 | 1 | 8,971 | 26,000 | 2.94 |
| 4 | 100 | 2 | 322 | 0 | 30,761 | 63,000 | 2.69 |
| 5 | 100 | 3 | 161 | 0 | 62,628 | 97,000 | 1.34 |

**Finding:** In this laptop-based test environment, adding API containers did not improve latency or throughput for 100 simulated users. All containers shared limited host CPU/memory capacity, so resource contention is a plausible explanation. These are **environment-specific measurements**, not proof that horizontal scaling is generally ineffective. Test durations and offered load should be considered when comparing throughput.

Supporting experiment notes are in [`docs/LOAD_TEST.md`](docs/LOAD_TEST.md); Locust output files are under `results/locust/`.

## 13. Cloud deployment on Railway

Two independent Railway services were deployed from the GitHub repository:

| Service | Role | Public address |
| --- | --- | --- |
| `SmartWaste_AI` | FastAPI backend and model inference | https://smartwasteai-production.up.railway.app |
| `practical-flow` | Streamlit user interface | https://practical-flow-production-8c757f39.up.railway.app |

The frontend's API base URL points to the backend service. The backend loads the saved `.keras` model and exposes an API health endpoint. Model Insights metrics and charts are bundled with the frontend deployment.

**Railway deployment notes:**

- Backend start command: `uvicorn main:app --host 0.0.0.0 --port 8000` (or an equivalent configuration using Railway's port setting).
- Frontend start command: `streamlit run app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true` (or an equivalent Railway-compatible configuration).
- Set the frontend API URL and backend `SMARTWASTE_ADMIN_KEY` using Railway service variables; do not hard-code secrets.
- Use the `/health` endpoint and the Streamlit Dashboard to verify model availability.
- Large model retraining jobs may saturate CPU/memory and slow inference on a small instance.

## 14. Repository structure

```text
SmartWaste_AI/
├── app.py                       # Streamlit UI
├── main.py                      # FastAPI service
├── Dockerfile
├── docker-compose.yml
├── docker-compose.load.yml
├── nginx.conf
├── locustfile.py
├── requirements.txt
├── README.md
├── src/                         # Model, training, preprocessing, prediction, retraining
├── scripts/                     # Setup and dataset utilities
├── notebook/
│   └── smartwaste_ai.ipynb      # Exploration, evaluation and interpretation
├── docs/                        # Additional documentation and load testing report
├── tests/                       # Automated tests
├── models/                      # Model files / metadata as available
├── data/                        # Dataset folders (usually excluded from Git)
└── results/                     # Evaluation charts, JSON results, Locust artifacts
```

## 15. Limitations and future improvements

- **Class imbalance and generalization:** The smaller trash class and limited imagery may reduce generalization to real-world environments. Collect more diverse, independently sourced images.
- **Prediction scores:** Model output scores are not necessarily calibrated confidence probabilities.
- **Inference scalability:** Local load tests showed latency deterioration under higher concurrency; benchmark and optimize CPU allocation, model serving, batching, and worker strategy.
- **Cloud retraining:** Move heavy training to a dedicated worker, persist datasets and model artifacts, and implement safe versioned model promotion/rollback.
- **Security:** Replace demonstration-grade administrator controls with production authentication/authorization, rate limiting, upload validation and monitoring before wider public use.
