import os
from PIL import Image

DATASET_PATH = "data_all"


def check_dataset():

    total = 0

    print("\n===== DATASET CHECK =====\n")

    for class_name in os.listdir(DATASET_PATH):

        class_path = os.path.join(DATASET_PATH, class_name)

        if os.path.isdir(class_path):

            images = os.listdir(class_path)

            print(f"{class_name}: {len(images)} images")

            total += len(images)

            corrupted = 0

            for img_name in images:

                img_path = os.path.join(class_path, img_name)

                try:
                    img = Image.open(img_path)
                    img.verify()

                except:
                    corrupted += 1

            print(f"Corrupted Images: {corrupted}\n")

    print(f"TOTAL IMAGES: {total}")


if __name__ == "__main__":
    check_dataset()