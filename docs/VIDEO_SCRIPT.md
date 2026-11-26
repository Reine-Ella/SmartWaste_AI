# Suggested rubric-aligned video script (camera on, clear microphone)

1. **Introduction (30–45s)**: State project problem and image categories. Show deployed web UI or Docker running.
2. **Dataset (45s)**: Show six classes, fixed train/val/test split, and size distribution.
3. **Notebook (1–2min)**: Run or show preprocessing, data augmentation, transfer learning, dropout, early stopping, loss/accuracy curves, confusion matrix, accuracy/precision/recall/F1 and insight charts. Explain findings.
4. **Correct prediction (1min)**: Upload *known-labeled, withheld* image in UI; show correct predicted class and model score. Repeat with another class.
5. **Retraining (2min)**: Go to Upload & Retrain, supply admin key (mask it), choose label, upload 2–3 new verified images, click Save, show API status, click Start retraining, refresh status after completion, explain candidate acceptance decision.
6. **Monitoring (45s)**: Show uptime, request metrics, model version. Clarify accuracy needs labels.
7. **Docker / Locust (1–2min)**: Show load-balanced deployment with 1/2/3 replicas. Show Locust report table with real p95 latency, throughput, fail %.
8. **Close (30s)**: Repo README, files, hosted URL, limitations and next steps.

Do NOT pretend a prediction is correct without checking its true label, or invent evaluation/load test numbers.
