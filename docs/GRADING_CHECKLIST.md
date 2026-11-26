# Rubric tracker — mark only after demonstrating each item

Your rubric describes a goal, not an automatically achieved grade. Capture evidence for each requirement.

## Video demonstration (5 pts target)
- [ ] Camera turned on, audio understandable, interface easy to follow.
- [ ] User uploads a withheld image and the model predicts the **correct** class.
- [ ] Show new labeled image upload, saving, the retraining trigger and completion result.
- [ ] Explain whether the candidate was accepted and why.

## Retraining process (10 pts target)
- [x] `src/retraining.py` and `src/train.py` code included.
- [ ] Trained model file exists after training.
- [x] Upload and save labeled training images implemented in API/UI.
- [x] Uploaded images receive consistent RGB resizing before training.
- [x] Retraining initializes from the previously trained custom model.
- [ ] Demonstrate retraining end-to-end locally (requires training and new images).

## Prediction process (10 pts target)
- [x] Prediction script/API/UI included.
- [ ] Model file exists after training.
- [ ] Show successful prediction of labeled, previously unseen examples.
- [ ] Confirm label ordering and correctness with multiple samples.

## Model evaluation (10 pts target)
- [x] Preprocessing shown in source code / notebook.
- [x] Optimization present: pretrained weights, dropout, augmentation, early stopping and LR schedule.
- [x] Accuracy, loss, precision, recall, F1, confusion matrix implemented.
- [ ] Run full notebook and capture metrics + graphs.
- [ ] Record your interpretation of results, classes with poorer performance, and limitations.

## Deployment (10 pts target)
- [x] Streamlit application and API source included.
- [x] Dockerfile and Compose included.
- [x] Three feature insight visualizations included in notebook.
- [ ] Start API and UI locally and demonstrate all tabs.
- [ ] Deploy online or demonstrate Docker setup and capture working URL/screenshots.

## Other original assignment requirements
- [x] Non-tabular image classification design.
- [x] `/health` status and request counters implemented.
- [x] Locust code included.
- [ ] Run load tests for 1, 2 and 3 Docker API replicas behind load balancer and report *real* results.
- [ ] Save screenshots, results, Github ZIP/URL and YouTube demo.

**Important:** This starter package doesn't contain a trained model, real performance metrics, completed cloud deployment, or video. Those outputs must come from your environment and experiments.
