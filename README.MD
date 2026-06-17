# 🧠 Brain Tumor MRI Classification & Streamlit Web App

<div align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
</div>

## 📌 نبذة عن المشروع | Overview
نظام متكامل يعتمد على **التعلم العميق (Deep Learning)** والرؤية الحاسوبية لتشخيص وتصنيف أورام الدماغ من خلال صور الرنين المغناطيسي (MRI). يقوم النظام بتصنيف الصور بدقة عالية إلى 4 فئات: (Glioma, Meningioma, Pituitary, No Tumor) مع تقديم واجهة مستخدم تفاعلية للأطباء والمستخدمين عبر تطبيق الويب `Streamlit`.

---

## 👥 فريق العمل والمساهمون | Contributors
تم بناء وتطوير هذا المشروع بشكل جماعي متكامل من قبل:
* **خولة فايز** & **نوار العصيمي**

---

## 🛠️ البنية البرمجية وهندسة المشروع | Project Architecture

المشروع مبني على خط إنتاج هندسي موزع على عدة ملفات برمجية لضمان كفاءة التعديل والصيانة (Clean Code):

1. **`check.py`:** فحص البيانات الاستباقي والتأكد من سلامة ملفات الصور البرمجية وحذف أي صور تالفة أو غير قابلة للقراءة الإحصائية.
2. **`split.py`:** تقسيم مجموعة البيانات تلقائياً وبشكل عشوائي موزع إلى مجموعات: التدريب (70%)، التحقق (15%)، والاختبار (15%).
3. **`training.py`:** بناء خط تدريب النموذج المعتمد على هندسة نقل التعلم (Transfer Learning) عبر خوارزمية **EfficientNetB0** المتقدمة واستخدام تقنية (Fine-Tuning) لرفع الدقة لأعلى من 90%.
4. **`valuation.py`:** تقييم النموذج التدريبي واستخراج تقرير التصنيف الشامل ومصفوفة الارتباك (Confusion Matrix) لضمان موثوقية التشخيص الطبي.
5. **`predicion.py`:** كود برمي مستقل مخصص لعمل التوقعات السريعة والفردية على الصور الطبية الجديدة للتأكد من أداء النموذج.
6. **`app.py`:** واجهة التطبيق التفاعلية الكاملة المبنية بـ `Streamlit` والتي تتيح للمستخدم رفع صورة الأشعة الطبية مباشرة ليقوم الذكاء الاصطناعي بتحليلها وإعطاء التشخيص الطبي مع نسبة الثقة فوراً.

---

## 📊 النتائج والمخرجات | Model Evaluation
* **النموذج المستخدم:** EfficientNetB0 Pre-trained Network.
* **الدقة المتوقعة (Accuracy):** 90%+ بفضل تقنيات التحسين وتقليل معدل التعلم التدريجي (ReduceLROnPlateau).

---

## 🚀 التقنيات المستخدمة | Tech Stack
* **TensorFlow & Keras** (لبناء النماذج الشبكية العميقة وتدريبها)
* **Streamlit** (لتطوير واجهة مستخدم الويب السحابية)
* **OpenCV & Pillow** (لمعالجة الصور الطبية وهندستها)
* **Scikit-Learn** (لحساب مقاييس الدقة ومصفوفات التقييم)
