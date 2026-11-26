"""Streamlit frontend. Set SMARTWASTE_API_URL if backend is remote."""
import os
import io
import time
import requests
import streamlit as st
from PIL import Image

API = os.getenv('SMARTWASTE_API_URL', 'http://127.0.0.1:8000').rstrip('/')
st.set_page_config(page_title='SmartWaste AI', page_icon='♻️', layout='wide')
st.markdown("""<style>
.block-container{padding-top:2rem;max-width:1250px}
h1,h2,h3{letter-spacing:-.025em}
[data-testid="stMetric"]{background:#f0fdf4;padding:1rem;border-radius:1rem;border:1px solid #d1fae5}
</style>""", unsafe_allow_html=True)
st.title('♻️ SmartWaste AI')
st.caption('Image classification • Model insights • Controlled retraining')

@st.cache_data(ttl=4)
def get_status():
    try:
        r = requests.get(f'{API}/status', timeout=6)
        r.raise_for_status()
        return r.json(), None
    except requests.RequestException as e:
        return None, str(e)

status, error = get_status()
if error:
    st.error(f'API unavailable: {error}. Start the FastAPI server first.')
    st.stop()

page = st.sidebar.radio('Navigation', ['Dashboard', 'Predict', 'Upload & Retrain', 'Model Insights'])
st.sidebar.caption(f'Backend: {API}')
if page == 'Dashboard':
    st.header('Operations overview')
    cols = st.columns(4)
    cols[0].metric('Model', 'Ready' if status['model_loaded'] else 'Not trained')
    cols[1].metric('Uptime (seconds)', status['uptime_seconds'])
    cols[2].metric('Predictions / Requests', status['metrics']['requests'])
    cols[3].metric('Last latency (ms)', status['metrics']['last_latency_ms'] or '—')
    st.subheader('Model details')
    st.json(status['metadata'] or {'help': 'Run training to generate model metrics.'})
    st.caption('Displayed classification scores are not proof of real-world accuracy. Evaluated accuracy needs labeled test examples.')

elif page == 'Predict':
    st.header('Classify an image')
    file = st.file_uploader('Upload a JPG or PNG of waste', type=['jpg','jpeg','png'])
    if file is not None:
        st.image(file, caption='Uploaded image', width=330)
        if st.button('🔎 Predict category', type='primary'):
            try:
                with st.spinner('Classifying...'):
                    res = requests.post(f'{API}/predict', files={'file': (file.name, file.getvalue(), file.type or 'image/jpeg')}, timeout=90)
                if res.ok:
                    obj = res.json()
                    st.success(f"Prediction: {obj['prediction'].upper()}")
                    st.metric('Model score', f"{obj['confidence']*100:.1f}%")
                    st.bar_chart(obj['scores'])
                else:
                    st.error(f'{res.status_code}: {res.text}')
            except requests.RequestException as e:
                st.error(str(e))

elif page == 'Upload & Retrain':
    st.header('Upload labeled images & retrain')
    st.info('Administrator functionality. Only upload images whose correct labels you have verified. Test images must not be uploaded here.')
    key = st.text_input('Admin key', type='password', help='Local default: local-demo-key. Change before deploying.')
    label = st.selectbox('Correct class label', status['classes'])
    files = st.file_uploader('Upload multiple labeled photos', type=['jpg','jpeg','png'], accept_multiple_files=True)
    if st.button('💾 Save images', disabled=not files):
        try:
            sent = [('files',(f.name, f.getvalue(), f.type or 'image/jpeg')) for f in files]
            r = requests.post(f'{API}/upload-training', data={'label':label}, files=sent, headers={'X-Admin-Key':key}, timeout=120)
            if r.ok:
                st.success(f"Saved {r.json()['saved_count']} labeled images as {label}")
            else:
                st.error(f'{r.status_code}: {r.text}')
        except requests.RequestException as e:
            st.error(str(e))
    epochs = st.slider('Retraining epochs', 1, 15, 4)
    if st.button('🚀 Start retraining', type='primary'):
        try:
            r = requests.post(f'{API}/retrain', params={'epochs':epochs}, headers={'X-Admin-Key':key}, timeout=15)
            if r.ok: st.success('Training job started. Use Refresh status below.')
            else: st.error(f'{r.status_code}: {r.text}')
        except requests.RequestException as e: st.error(str(e))
    if st.button('Refresh status'):
        get_status.clear()
        st.rerun()
    st.json(status['training'])
    st.caption('A new candidate must pass the promotion rule before becoming active. Baseline model remains available for prediction.')

elif page == 'Model Insights':
    st.header('Dataset & model insights')
    from pathlib import Path
    import json
    root = Path(__file__).resolve().parent
    report = root / 'results' / 'baseline_evaluation.json'
    if report.exists():
        obj = json.loads(report.read_text())
        c1,c2,c3,c4 = st.columns(4)
        c1.metric('Accuracy', f"{obj['accuracy']*100:.1f}%")
        c2.metric('Precision (macro)', f"{obj['precision_macro']*100:.1f}%")
        c3.metric('Recall (macro)', f"{obj['recall_macro']*100:.1f}%")
        c4.metric('F1 (macro)', f"{obj['f1_macro']*100:.1f}%")
    else: st.warning('Run baseline training to create evaluation results.')
    paths = [root / 'results' / f'{name}.png' for name in ('dataset_counts','brightness_by_class','saturation_by_class','edges_by_class','confusion_matrix','training_curves')]
    for path in paths:
        if path.exists():
            st.image(str(path), caption=path.stem.replace('_',' ').title(), use_container_width=True)
    if not any(p.exists() for p in paths):
        st.info('Run the Jupyter notebook to generate dataset charts and training figures.')
    st.markdown("""
---

# Dataset Analysis and Interpretation

This section explains the key patterns identified in
the SmartWaste AI dataset and their implications
for waste classification.

## 1. Dataset Distribution Analysis

The dataset contains 2,527 images divided into six
categories: cardboard, glass, metal, paper, plastic,
and trash.

### Key Findings

- Paper contains the highest number of images (594).
- Glass contains 501 images.
- Plastic contains 482 images.
- Metal contains 410 images.
- Cardboard contains 403 images.
- Trash contains the fewest images (137).

### Interpretation

The dataset is imbalanced because certain categories
contain substantially more images than others.

The trash category has fewer training examples,
which may limit the model's ability to recognize
different types of general waste.

### Recommendation

Collect additional images for underrepresented
categories, particularly trash, and consider
appropriate augmentation or class weighting.

---

## 2. Image Brightness Analysis

Brightness measures the average lightness of an
image using a pixel intensity scale from 0 to 255.

### Key Findings

- Glass and plastic images have relatively high
  average brightness.
- Cardboard images have the lowest average brightness.
- Metal, paper, and trash fall between these categories.

### Interpretation

The differences suggest that lighting conditions
and object appearance vary across waste categories.

However, brightness alone is insufficient to
reliably distinguish the six waste types.

### Recommendation

Use consistent preprocessing and appropriate
brightness augmentation to improve robustness
under different lighting conditions.

---

## 3. Color Saturation Analysis

Color saturation measures the intensity or richness
of colors within an image.

### Key Findings

- Cardboard has the highest average saturation.
- Plastic has the lowest average saturation.
- Glass, metal, paper, and trash have intermediate values.

### Interpretation

The dataset contains noticeable differences in
color intensity across categories.

These variations may reflect object colors,
backgrounds, or lighting conditions.

Color saturation can help describe the dataset,
but it should not be treated as sufficient
evidence for identifying a material.

### Recommendation

Apply appropriate color augmentation during
training to improve generalization.

---

## 4. Edge Intensity and Texture Analysis

Edge intensity measures changes in pixel brightness
and provides an approximate description of image
texture and object boundaries.

### Key Findings

- Paper has the highest average edge intensity.
- Metal has the second-highest value.
- Plastic and trash have relatively low values.

### Interpretation

Paper images show stronger edge patterns,
possibly because of folds, printed content,
and overlapping surfaces.

Metal images may contain sharp boundaries
and reflective details.

Plastic and trash images show lower average
edge intensity in this dataset.

These measurements describe visible image
characteristics, not necessarily the features
used internally by the neural network.

### Recommendation

Use suitable image augmentation and examine
additional examples to understand how texture
varies across categories.

---

## 5. Confusion Matrix Interpretation

The confusion matrix compares actual categories
with the categories predicted by the model.

### Key Findings

- Paper: 83 out of 90 correctly classified (92.2%).
- Metal: 54 out of 62 correctly classified (87.1%).
- Cardboard: 50 out of 61 correctly classified (82.0%).
- Glass: 57 out of 76 correctly classified (75.0%).
- Plastic: 52 out of 73 correctly classified (71.2%).
- Trash: 12 out of 22 correctly classified (54.5%).

### Interpretation

Paper is the strongest-performing category,
while trash is the weakest.

The model frequently confuses plastic with glass.
For example, 14 plastic test images were
incorrectly classified as glass.

This suggests that certain categories contain
visual similarities that make classification difficult.

### Recommendation

Improve the representation of difficult categories
and analyze misclassified images to identify
potential sources of error.

---

## 6. Model Training Performance

The model was trained using MobileNetV2
and transfer learning.

### Results

- Final training accuracy: 85.96%
- Final validation accuracy: 87.00%
- Test accuracy: 80.21%
- Macro precision: 78.46%
- Macro recall: 77.01%
- Macro F1-score: 77.50%

### Interpretation

Training and validation accuracy increased
while their respective losses decreased.

This indicates that the model learned useful
classification patterns during training.

However, test accuracy is lower than validation
accuracy, suggesting that generalization
could be improved.

### Recommendation

Consider additional training-data augmentation,
class balancing, and controlled fine-tuning.

Compare candidate improvements using validation
data rather than repeatedly optimizing against
the held-out test dataset.

---

## 7. Overall Conclusion

The SmartWaste AI model demonstrates the ability
to classify six categories of waste images.

The analysis highlights three important findings:

1. Dataset imbalance may contribute to weaker
   performance in underrepresented categories.

2. Brightness, color saturation, and edge intensity
   differ across waste categories, revealing
   measurable characteristics of the images.

3. The model achieves 80.21% test accuracy,
   but classification performance varies
   significantly across categories.

### Final Recommendation

Future improvements should focus on collecting
more diverse training images, improving
underrepresented categories, and optimizing
the model through controlled experiments.

These improvements may increase classification
reliability and generalization to new images.
""")