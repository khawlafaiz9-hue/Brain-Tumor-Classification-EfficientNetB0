import tensorflow as tf
import numpy as np
import json

from tensorflow.keras.utils import (
    load_img,
    img_to_array
)


model = tf.keras.models.load_model(
    "models/final_model.keras"
)


with open("models/class_names.json") as f:
    class_names = json.load(f)


IMAGE_PATH = r"C:\Users\pc\brain_tumor_project\data_phase2\test\glioma\Te-gl_4.jpg"

img = load_img(
    IMAGE_PATH,
    target_size=(224,224)
)


img_array = img_to_array(img)

img_array = img_array / 255.0

img_array = np.expand_dims(img_array, axis=0)


prediction = model.predict(img_array)


predicted_class = class_names[np.argmax(prediction)]

confidence = np.max(prediction)


print(f"Prediction: {predicted_class}")
print(f"Confidence: {confidence:.4f}")