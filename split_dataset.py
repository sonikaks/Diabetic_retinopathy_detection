import os
import random
import shutil

SOURCE_DIR = "Messidor-2+EyePac_Balanced"
DEST_DIR = "data"

TRAIN_PERCENT = 0.8

# create base dirs
os.makedirs(f"{DEST_DIR}/train", exist_ok=True)
os.makedirs(f"{DEST_DIR}/val", exist_ok=True)

# loop through each class
for class_folder in os.listdir(SOURCE_DIR):
    src_path = os.path.join(SOURCE_DIR, class_folder)

    images = os.listdir(src_path)
    random.shuffle(images)

    split_point = int(len(images) * TRAIN_PERCENT)

    train_imgs = images[:split_point]
    val_imgs   = images[split_point:]

    os.makedirs(f"{DEST_DIR}/train/{class_folder}", exist_ok=True)
    os.makedirs(f"{DEST_DIR}/val/{class_folder}", exist_ok=True)

    # copy training images
    for img in train_imgs:
        shutil.copy(
            os.path.join(src_path, img),
            f"{DEST_DIR}/train/{class_folder}/{img}"
        )

    # copy validation images
    for img in val_imgs:
        shutil.copy(
            os.path.join(src_path, img),
            f"{DEST_DIR}/val/{class_folder}/{img}"
        )

print(" Dataset successfully split into Train and Validation folders.")