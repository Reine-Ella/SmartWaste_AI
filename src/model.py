"""Model architecture. Image values arrive in [0,255]; rescaling lives in model."""
import tensorflow as tf
from src.config import CLASSES, IMAGE_SIZE

def make_model(pretrained=True):
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name='image')
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1.0, name='mobilenet_normalize')(inputs)
    x = tf.keras.layers.RandomFlip('horizontal')(x)
    x = tf.keras.layers.RandomRotation(0.05)(x)
    backbone = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights='imagenet' if pretrained else None,
        input_shape=(*IMAGE_SIZE, 3),
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation='softmax', name='class_probs')(x)
    model = tf.keras.Model(inputs, outputs, name='SmartWasteMobileNetV2')
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model
