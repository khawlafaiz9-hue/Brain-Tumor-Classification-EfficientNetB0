
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from pathlib import Path
# =========================================================
# SETTINGS
# =========================================================
BASE_DIR = Path(r"C:\Users\DELL\Desktop\brain_tumor")


DATA_DIR = BASE_DIR / "data_phase2"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"

MODELS_DIR = BASE_DIR / "models"


IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 25
FINE_TUNE_EPOCHS = 20
SEED = 42

os.makedirs("models", exist_ok=True)

# =========================================================
# LOAD DATASETS
# =========================================================
classes = [
    "glioma",
    "meningioma",
    "pituitary",
    "notumor"
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def count_images_by_class(root_dir: Path, class_names: list[str]) -> dict:
    counts = {}

    for class_name in class_names:
        class_dir = root_dir / class_name

        if not class_dir.exists():
            counts[class_name] = 0
            continue

        counts[class_name] = len([
            p for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ])

    return counts

train_ds = tf.keras.utils.image_dataset_from_directory(
    "data_phase2/train",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    color_mode="rgb",
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "data_phase2/val",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    color_mode="rgb",
    shuffle=False
)

class_names = train_ds.class_names

print("\nCLASS NAMES:")
print(class_names)

# =========================================================
# SAVE CLASS NAMES
# =========================================================

with open("models/class_names.json", "w") as f:
    json.dump(class_names, f)

# =========================================================
# PERFORMANCE OPTIMIZATION
# =========================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = (
    train_ds
    .cache()
    .shuffle(1000)
    .prefetch(buffer_size=AUTOTUNE)
)

val_ds = (
    val_ds
    .cache()
    .prefetch(buffer_size=AUTOTUNE)
)

# =========================================================
# MEDICAL AUGMENTATION
# =========================================================

augmentation = tf.keras.Sequential([

    layers.RandomFlip("horizontal"),

    layers.RandomRotation(0.08),

    layers.RandomZoom(0.08),

    layers.RandomContrast(0.08)

])

# =========================================================
# LABEL SMOOTHING
# =========================================================

loss_fn = tf.keras.losses.CategoricalCrossentropy(
    label_smoothing=0.1
)

# =========================================================
# ATTENTION BLOCK
# =========================================================

def attention_block(x):

    attention = layers.GlobalAveragePooling2D()(x)

    attention = layers.Dense(
        x.shape[-1] // 8,
        activation='relu'
    )(attention)

    attention = layers.Dense(
        x.shape[-1],
        activation='sigmoid'
    )(attention)

    attention = layers.Reshape(
        (1,1,x.shape[-1])
    )(attention)

    return layers.Multiply()([x, attention])

# =========================================================
# LOAD EFFICIENTNET
# =========================================================

base_model = EfficientNetB0(

    include_top=False,

    weights="imagenet",

    input_shape=(224,224,3)

)

base_model.trainable = False

# =========================================================
# BUILD MODEL
# =========================================================

inputs = tf.keras.Input(
    shape=(224,224,3)
)

x = augmentation(inputs)

x = tf.keras.applications.efficientnet.preprocess_input(x)

x = base_model(
    x,
    training=False
)

# Attention
x = attention_block(x)

# Pooling
x = layers.GlobalAveragePooling2D()(x)

# Normalization
x = layers.BatchNormalization()(x)

# Dropout
x = layers.Dropout(0.5)(x)

# Dense Layer
x = layers.Dense(
    512,
    activation='relu'
)(x)

x = layers.BatchNormalization()(x)

x = layers.Dropout(0.3)(x)

# Output
outputs = layers.Dense(
    4,
    activation='softmax'
)(x)

# Final Model
model = tf.keras.Model(
    inputs,
    outputs
)

# =========================================================
# COMPILE INITIAL MODEL
# =========================================================

model.compile(

    optimizer=tf.keras.optimizers.AdamW(
        learning_rate=1e-4,
        weight_decay=1e-4
    ),

    loss=loss_fn,

    metrics=['accuracy']

)

# =========================================================
# MODEL SUMMARY
# =========================================================

model.summary()

# =========================================================
# CALLBACKS
# =========================================================

checkpoint = ModelCheckpoint(

    "models/best_model.keras",

    monitor="val_accuracy",

    save_best_only=True,

    verbose=1

)

early_stop = EarlyStopping(

    monitor="val_loss",

    patience=12,

    restore_best_weights=True,

    verbose=1

)

reduce_lr = ReduceLROnPlateau(

    monitor='val_loss',

    factor=0.3,

    patience=4,

    verbose=1

)

# =========================================================
# INITIAL TRAINING
# =========================================================

print("\n===================================")
print("INITIAL TRAINING STARTED")
print("===================================\n")

history = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS,

    callbacks=[
        checkpoint,
        early_stop,
        reduce_lr
    ]

)

# =========================================================
# FINE TUNING
# =========================================================

print("\n===================================")
print("STARTING FINE TUNING")
print("===================================\n")

base_model.trainable = True

# فتح آخر 80 طبقة فقط
for layer in base_model.layers[:-80]:

    layer.trainable = False

# إعادة Compile
model.compile(

    optimizer=tf.keras.optimizers.AdamW(

        learning_rate=1e-5,

        weight_decay=1e-4

    ),

    loss=loss_fn,

    metrics=['accuracy']

)

# Fine Tuning
fine_history = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=FINE_TUNE_EPOCHS,

    callbacks=[
        checkpoint,
        early_stop,
        reduce_lr
    ]

)

# =========================================================
# SAVE FINAL MODEL
# =========================================================

model.save(
    "models/final_model.keras"
)

print("\n===================================")
print("FINAL MODEL SAVED SUCCESSFULLY")
print("EXPECTED ACCURACY: 90%+")
print("===================================")

# =========================================================
# PLOT TRAINING HISTORY
# =========================================================

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

loss = history.history['loss']
val_loss = history.history['val_loss']

plt.figure(figsize=(12,5))

# Accuracy
plt.subplot(1,2,1)

plt.plot(acc)
plt.plot(val_acc)

plt.title("Training Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend([
    "Train",
    "Validation"
])

# Loss
plt.subplot(1,2,2)

plt.plot(loss)
plt.plot(val_loss)

plt.title("Training Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend([
    "Train",
    "Validation"
])

plt.show()