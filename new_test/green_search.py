import os
import cv2
import numpy as np
import random
import sys

# --- Beállítások ---
base_folder = r"C:\Imi\Ai_agriculture\new_test"
input_images = os.path.join(base_folder, "input_images")
input_labels = os.path.join(base_folder, "input_labels")  # eredeti YOLO txt-k
dataset_folder = os.path.join(base_folder, "dataset_tiles")
overlay_folder = os.path.join(base_folder, "overlays_tiles")

tile_size = 640  # tile méret
overlap = 0.2  # 20% átfedés

train_ratio, val_ratio, test_ratio = 0.7, 0.2, 0.1

# --- Mappák létrehozása ---
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(dataset_folder, "images", split), exist_ok=True)
    os.makedirs(os.path.join(dataset_folder, "labels", split), exist_ok=True)
os.makedirs(overlay_folder, exist_ok=True)


def save_overlay(img, label_path, save_path, alpha=0.4):
    """YOLO annotáció overlay készítése"""
    h, w, _ = img.shape
    overlay = img.copy()

    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                coords = list(map(float, parts[1:]))
                pts = []
                for i in range(0, len(coords), 2):
                    x = int(coords[i] * w)
                    y = int(coords[i + 1] * h)
                    pts.append([x, y])
                pts = np.array(pts, dtype=np.int32)
                cv2.fillPoly(overlay, [pts], (0, 0, 255))  # piros poligon

    blended = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    cv2.imwrite(save_path, blended)


def slice_image_and_labels(img_path, label_path, save_dir, split):
    """Kép + YOLO txt feldarabolása kisebb tile-okra (átfedéssel)"""
    img = cv2.imread(img_path)
    h, w, _ = img.shape
    base = os.path.splitext(os.path.basename(img_path))[0]

    labels = []
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            for line in f.readlines():
                parts = line.strip().split()
                cls = int(parts[0])
                coords = list(map(float, parts[1:]))
                poly = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
                labels.append((cls, poly))

    step = int(tile_size * (1 - overlap))
    tile_id = 0

    for y0 in range(0, h - tile_size + 1, step):
        for x0 in range(0, w - tile_size + 1, step):
            x1, y1 = x0 + tile_size, y0 + tile_size
            tile = img[y0:y1, x0:x1]

            tile_name = f"{base}_{tile_id}.jpg"
            save_img = os.path.join(save_dir, "images", split, tile_name)
            save_lbl = os.path.join(
                save_dir, "labels", split, tile_name.replace(".jpg", ".txt")
            )
            save_overlay_path = os.path.join(overlay_folder, f"{split}_{tile_name}")

            cv2.imwrite(save_img, tile)

            with open(save_lbl, "w") as out:
                for cls, poly in labels:
                    new_poly = []
                    for px, py in poly:
                        abs_x, abs_y = px * w, py * h
                        if x0 <= abs_x < x1 and y0 <= abs_y < y1:
                            new_x = (abs_x - x0) / tile_size
                            new_y = (abs_y - y0) / tile_size
                            new_poly.extend([new_x, new_y])
                    if len(new_poly) >= 6:
                        out.write(
                            f"{cls} " + " ".join(f"{p:.6f}" for p in new_poly) + "\n"
                        )

            # Overlay mentése
            save_overlay(tile, save_lbl, save_overlay_path)

            tile_id += 1


# --- Fő futás ---
files = [
    f for f in os.listdir(input_images) if f.lower().endswith((".jpg", ".jpeg", ".png"))
]
random.shuffle(files)

n = len(files)
train_end = int(n * train_ratio)
val_end = int(n * (train_ratio + val_ratio))

for idx, filename in enumerate(files):
    image_path = os.path.join(input_images, filename)
    label_path = os.path.join(input_labels, os.path.splitext(filename)[0] + ".txt")

    if idx < train_end:
        split = "train"
    elif idx < val_end:
        split = "val"
    else:
        split = "test"

    slice_image_and_labels(image_path, label_path, dataset_folder, split)
    print(f"✅ Feldarabolva: {filename} → {split}")

# --- YAML fájl ---
yaml_path = os.path.join(dataset_folder, "data.yaml")
with open(yaml_path, "w") as f:
    f.write(
        f"path: {dataset_folder}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: 1\n"
        f"names: ['weed']\n"
    )

print("🎉 Tile dataset + overlay kész 20% overlap-pel:", yaml_path)
