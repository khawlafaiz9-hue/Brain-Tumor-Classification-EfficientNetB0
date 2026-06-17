import os
import shutil
import random
from pathlib import Path


BASE_DIR = Path(r"C:\Users\DELL\Desktop\final")

RAW_DIR = BASE_DIR / "data_all"
OUTPUT_DIR = BASE_DIR / "data_phase2"

classes = [
    "glioma",
    "meningioma",
    "pituitary",
    "notumor"
]


for split in ["train", "val", "test"]:

    for cls in classes:

        os.makedirs(
            os.path.join(OUTPUT_DIR, split, cls),
            exist_ok=True
        )


train_ratio = 0.70
val_ratio = 0.15
test_ratio = 0.15


for cls in classes:

    class_dir = os.path.join(RAW_DIR , cls)

    images = os.listdir(class_dir)

    random.shuffle(images)

    total = len(images)

    train_end = int(total * train_ratio)

    val_end = int(total * (train_ratio + val_ratio))

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]


    for img in train_images:

        shutil.copy(
            os.path.join(class_dir, img),
            os.path.join(OUTPUT_DIR, "train", cls)
        )


    for img in val_images:

        shutil.copy(
            os.path.join(class_dir, img),
            os.path.join(OUTPUT_DIR, "val", cls)
        )
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
image = [f for f in os. listdir(class_dir) if os.path.splitext(f)[1].lower()in IMAGE_EXTENSIONS]
for img in test_images:

        shutil.copy(
            os.path.join(class_dir, img),
            os.path.join(OUTPUT_DIR, "test", cls)
        )


    print(f"{cls} completed")


print("\nDATA SPLITTING DONE")