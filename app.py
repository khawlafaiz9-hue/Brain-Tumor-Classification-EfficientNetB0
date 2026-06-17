import streamlit as st
import json
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# تحميل النموذج
model = load_model("models/best_model.keras")

# تحميل أسماء الفئات
with open("models/class_names.json", "r") as f:
    class_names = json.load(f)

# عنوان الصفحة
st.title("Brain Tumor Detection")

st.write("Upload an MRI image and the AI will predict the tumor type.")

# رفع الصورة
uploaded_file = st.file_uploader(
    "Choose an MRI image",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:

    # عرض الصورة
    img = Image.open(uploaded_file)

    st.image(img, caption="Uploaded Image", use_container_width=True)

    # تغيير حجم الصورة
    img = img.resize((224, 224))

    # تحويل الصورة إلى array
    img_array = image.img_to_array(img)

    # إضافة بعد جديد
    img_array = np.expand_dims(img_array, axis=0)

    # تطبيع الصورة
    img_array = img_array / 255.0

    # التوقع
    prediction = model.predict(img_array)

    # استخراج الفئة
    predicted_class = np.argmax(prediction)

    # نسبة الثقة
    confidence = np.max(prediction) * 100

    # عرض النتيجة
    st.success(f"Prediction: {class_names[predicted_class]}")

    st.info(f"Confidence: {confidence:.2f}%")
    