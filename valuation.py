import tensorflow as tf
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

import json
import os
from PIL import Image


model = tf.keras.models.load_model(
    "models/final_model.keras"
)


test_ds = tf.keras.utils.image_dataset_from_directory(

    "data_phase2/test",

    image_size=(224,224),

    batch_size=32,

    shuffle=False

)


class_names = test_ds.class_names


y_true = []
y_pred = []


os.makedirs(
    "models/misclassified_images",
    exist_ok=True
)


index = 0


for images, labels in test_ds:

    predictions = model.predict(images)

    preds = np.argmax(predictions, axis=1)


    y_true.extend(labels.numpy())
    y_pred.extend(preds)


    for i in range(len(images)):

        if labels[i] != preds[i]:

            img = images[i].numpy().astype("uint8")

            Image.fromarray(img).save(
                f"models/misclassified_images/error_{index}.png"
            )

            index += 1


# =========================
# CONFUSION MATRIX
# =========================

cm = confusion_matrix(y_true, y_pred)


plt.figure(figsize=(8,6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")

plt.savefig("models/confusion_matrix.png")

plt.show()


# =========================
# CLASSIFICATION REPORT
# =========================

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names
)


print(report)


with open(
    "models/classification_report.txt",
    "w"
) as f:

    f.write(report)


print("\nEVALUATION COMPLETED")