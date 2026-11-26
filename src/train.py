"""Train, evaluate and optionally stage an updated model without changing the test split."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from src.config import CLASSES, DATA, IMAGE_SIZE, MODEL_PATH, META_PATH, RESULTS, MODELS
from src.model import make_model

SEED = 42

def dataset_for(path: Path, shuffle=False, batch_size=24):
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}. Run python -m scripts.download_dataset first.')
    ds = tf.keras.utils.image_dataset_from_directory(
        str(path), labels='inferred', label_mode='int', class_names=CLASSES,
        image_size=IMAGE_SIZE, batch_size=batch_size, shuffle=shuffle, seed=SEED if shuffle else None,
    )
    return ds.prefetch(tf.data.AUTOTUNE)

def evaluate(model, test_dir=None, prefix='baseline'):
    ds = dataset_for(Path(test_dir) if test_dir else DATA / 'test')
    y_true, y_pred = [], []
    for x, y in ds:
        probs = model.predict(x, verbose=0)
        y_true.extend(y.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())
    loss, accuracy = model.evaluate(ds, verbose=0)
    report = classification_report(y_true, y_pred, labels=list(range(len(CLASSES))),
                                   target_names=CLASSES, output_dict=True, zero_division=0)
    result = {
        'accuracy': round(float(accuracy), 5),
        'loss': round(float(loss), 5),
        'precision_macro': round(float(precision_score(y_true, y_pred, average='macro', zero_division=0)), 5),
        'recall_macro': round(float(recall_score(y_true, y_pred, average='macro', zero_division=0)), 5),
        'f1_macro': round(float(f1_score(y_true, y_pred, average='macro', zero_division=0)), 5),
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist(),
        'classification_report': report,
        'sample_count': len(y_true),
    }
    (RESULTS / f'{prefix}_evaluation.json').write_text(json.dumps(result, indent=2))
    return result

def train(epochs=8, retrain=False, output_path=None):
    tf.keras.utils.set_random_seed(SEED)
    train_dir = DATA / ('retrain_train' if retrain else 'train')
    train_ds = dataset_for(train_dir, shuffle=True)
    val_ds = dataset_for(DATA / 'val')
    if retrain:
        if not MODEL_PATH.exists():
            raise FileNotFoundError('Train baseline model before retraining.')
        model = tf.keras.models.load_model(str(MODEL_PATH))
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
                      loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    else:
        model = make_model(pretrained=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    target = Path(output_path) if output_path else MODEL_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(target))
    if not retrain:
        # Assignment also accepts .h5; .keras is the main runtime format.
        try:
            model.save(str(MODELS / 'smartwaste_model.h5'))
        except Exception as exc:
            print('Optional legacy .h5 export unavailable:', exc)
    kind = 'candidate' if retrain else 'baseline'
    evaluation = evaluate(model, test_dir=DATA / ('val' if retrain else 'test'), prefix=kind)
    validation_evaluation = evaluate(model, test_dir=DATA / 'val', prefix=f'{kind}_validation') if not retrain else evaluation
    (RESULTS / f'{kind}_history.json').write_text(json.dumps(history.history, indent=2))
    metadata = {'classes': CLASSES, 'model': model.name, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'version': kind, 'evaluation': {key: evaluation[key] for key in ('accuracy','loss','precision_macro','recall_macro','f1_macro')}}
    if not retrain:
        metadata['validation_f1_macro'] = validation_evaluation['f1_macro']
        META_PATH.write_text(json.dumps(metadata, indent=2))
    print('Saved model:', target)
    print('Evaluation:', json.dumps(metadata['evaluation'], indent=2))
    return evaluation

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=8)
    args = parser.parse_args()
    train(epochs=args.epochs)
