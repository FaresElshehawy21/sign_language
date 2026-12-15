"""Model definitions. Same preprocessing as inference comes from src/preprocessing.py.
Augmentation never flips horizontally (handedness / sign meaning, Hard Rule 5)."""
from tensorflow import keras
from tensorflow.keras import layers


def augment_block():
    # Only active during training. Small rotation/zoom/shift, NO flip.
    return keras.Sequential([
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomTranslation(0.1, 0.1),
    ], name="augment")


def build_cnn_baseline(n_classes: int = 24):
    return keras.Sequential([
        keras.Input((28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ], name="cnn_baseline")


def build_cnn_advanced(n_classes: int = 24, dropout: float = 0.3):
    inputs = keras.Input((28, 28, 1))
    x = augment_block()(inputs)
    for filters in (32, 64, 128):
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(dropout)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="cnn_advanced")


def build_landmark_mlp(n_classes: int = 24, hidden=(256, 128), dropout: float = 0.3):
    inputs = keras.Input((63,))          # 21 landmarks x (x, y, z), already normalized
    x = inputs
    for h in hidden:
        x = layers.Dense(h, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="landmark_mlp")