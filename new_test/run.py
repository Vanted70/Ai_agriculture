import cv2
import numpy as np
import os
import random

# Bemeneti képek mappa
input_folder = r"C:\Imi\Ai_agriculture\new_test\input_images"

# Kimeneti dataset mappa
dataset_path = "dataset"
image_dir = os.path.join(dataset_path, "images")
label_dir = os.path.join(dataset_path, "labels")

# Train/val/test arány
train_ratio, val_ratio, test_ratio = 0.7, 0.2, 0.1

# YOLO dataset struktúra létrehozása
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(image_dir, split), exist_ok=True)
    os.makedirs(os.path.join(label_dir, split), exist_ok=True)

# Összes fájl betöltése és keverése
files = [
    f for f in os.listdir(input_folder) if f.lower().endswith((".png", ".jpg", ".jpeg"))
]
random.shuffle(files)

n = len(files)
train_end = int(n * train_ratio)
val_end = train_end + int(n * val_ratio)

# Színtartomány zöldhez (állítható)
lower_green = np.array([35, 40, 40])
upper_green = np.array([85, 255, 255])

# Feldolgozás
for idx, filename in enumerate(files):
    filepath = os.path.join(input_folder, filename)
    img = cv2.imread(filepath)

    # HSV konvertálás
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_green, upper_green)

    # Dataset split kiválasztása
    if idx < train_end:
        split = "train"
    elif idx < val_end:
        split = "val"
    else:
        split = "test"

    # Kép mentés
    save_img_path = os.path.join(image_dir, split, filename)
    cv2.imwrite(save_img_path, img)

    # Maszk mentés (ugyanazzal a névvel, csak .png)
    base_name = os.path.splitext(filename)[0] + ".png"
    save_mask_path = os.path.join(label_dir, split, base_name)
    cv2.imwrite(save_mask_path, mask)

    print(f"✅ {filename} → {split} set")

print("🎉 Dataset készen van YOLOv8-hoz!")
