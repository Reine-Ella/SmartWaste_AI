"""Controlled retraining: combines base train set + labeled incoming images, never test set."""
from pathlib import Path
import shutil
from src.config import DATA, CLASSES, MODEL_PATH, MODELS, META_PATH


def prepare_retraining_data():
    incoming = DATA / 'incoming'
    base = DATA / 'train'
    staging = DATA / 'retrain_train'
    if not base.exists():
        raise ValueError('Base training dataset is missing')
    new_count = sum(len(list((incoming / cls).glob('*'))) for cls in CLASSES) if incoming.exists() else 0
    if new_count < 1:
        raise ValueError('No labeled new images available for retraining. Upload images first.')
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(base, staging)
    for label in CLASSES:
        target_dir = staging / label
        target_dir.mkdir(parents=True, exist_ok=True)
        for item in (incoming / label).glob('*.jpg'):
            shutil.copy2(item, target_dir / f'added_{item.name}')
    return new_count

def retrain_and_promote(epochs=4):
    """Called from a background worker. Deploy only if candidate macro F1 is not worse."""
    from src.train import train
    import json
    from datetime import datetime, timezone
    import tensorflow as tf
    incoming_count = prepare_retraining_data()
    candidate = MODELS / 'candidate_model.keras'
    metrics = train(epochs=epochs, retrain=True, output_path=candidate)
    meta = json.loads(META_PATH.read_text())
    old_f1 = float(meta.get('validation_f1_macro', 0))
    passed = float(metrics['f1_macro']) >= old_f1 - 0.00001
    if passed:
        # Replace on disk. API reloads under its model lock after this worker returns.
        import os
        os.replace(candidate, MODEL_PATH)
        meta['version'] = 'retrained-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        meta['created_utc'] = datetime.now(timezone.utc).isoformat()
        # Evaluate on test only after validation-based promotion, not to decide promotion.
        from src.train import evaluate
        candidate_model = tf.keras.models.load_model(str(MODEL_PATH))
        final_test = evaluate(candidate_model, prefix='retrained_test')
        meta['evaluation'] = {key: final_test[key] for key in ('accuracy','loss','precision_macro','recall_macro','f1_macro')}
        meta['last_added_images'] = incoming_count
        meta['validation_f1_macro'] = metrics['f1_macro']
        META_PATH.write_text(json.dumps(meta, indent=2))
    return {'promoted': passed, 'added_images': incoming_count, 'candidate_metrics': {key: metrics[key] for key in ('accuracy','loss','precision_macro','recall_macro','f1_macro')}, 'previous_f1_macro': old_f1}
