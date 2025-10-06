import os
import cv2
import numpy as np
import random
import sys

# ---------- Alap beállítások ----------
base_folder = r"C:\Imi\Ai_agriculture\new_test"
input_folder = os.path.join(base_folder, "input_images")
dataset_folder = os.path.join(base_folder, "dataset_full")
overlay_folder = os.path.join(base_folder, "overlays_full")
mask_folder = os.path.join(base_folder, "masks_full")

# Mappák létrehozása
os.makedirs(input_folder, exist_ok=True)
os.makedirs(overlay_folder, exist_ok=True)
os.makedirs(mask_folder, exist_ok=True)
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(dataset_folder, "images", split), exist_ok=True)
    os.makedirs(os.path.join(dataset_folder, "labels", split), exist_ok=True)

# Train/val/test arány
train_ratio, val_ratio, test_ratio = 0.7, 0.2, 0.1

# HSV tartomány (zöld pixelek)
lower_green = np.array([30, 30, 30])
upper_green = np.array([90, 255, 255])


# ---------- YOLO label generálás ----------
def mask_to_yolo_seg(mask, label_path, class_id=0):
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    with open(label_path, "w") as f:
        for cnt in contours:
            if len(cnt) < 3:
                continue
            poly = []
            for point in cnt:
                x, y = point[0]
                poly.append(x / w)
                poly.append(y / h)
            if len(poly) >= 6:
                f.write(str(class_id) + " " + " ".join(f"{p:.6f}" for p in poly) + "\n")


# ---------- Finomított maszk készítése ----------
def generate_plant_mask(img):
    # HSV zöld alap maszk
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask_hsv = cv2.inRange(hsv, lower_green, upper_green)

    # CLAHE a textúra kiemelésére
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    img_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

    # Textúra kiemelés: szürke + Sobel
    gray = cv2.cvtColor(img_clahe, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = np.sqrt(sobelx**2 + sobely**2)
    sobel = np.uint8(np.clip(sobel, 0, 255))
    _, mask_texture = cv2.threshold(sobel, 30, 255, cv2.THRESH_BINARY)

    # NDGI jellegű zöld index (Green - Red) / (Green + Red)
    b, g, r = cv2.split(img)
    ndgi = (g.astype(float) - r.astype(float)) / (
        g.astype(float) + r.astype(float) + 1e-5
    )
    ndgi_norm = cv2.normalize(ndgi, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask_ndgi = cv2.threshold(ndgi_norm, 100, 255, cv2.THRESH_BINARY)

    # Kombinált maszk: HSV OR NDGI OR Texture
    combined_mask = cv2.bitwise_or(mask_hsv, mask_ndgi)
    combined_mask = cv2.bitwise_or(combined_mask, mask_texture)

    # Kis morfológiai műveletek a zaj csökkentésére
    kernel = np.ones((3, 3), np.uint8)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)

    return combined_mask


# ---------- Overlay készítése ----------
def visualize_yolo_seg(img, label_path, save_path, alpha=0.4):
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
                if pts.shape[0] >= 3:
                    cv2.fillPoly(overlay, [pts], (0, 0, 255))

    blended = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    cv2.imwrite(save_path, blended)


# ---------- Main ----------
files = [
    f for f in os.listdir(input_folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))
]
if not files:
    print("⚠️ Nincsenek képek az input mappában:", input_folder)
    sys.exit(1)

random.shuffle(files)
n = len(files)
train_end = int(n * train_ratio)
val_end = int(n * (train_ratio + val_ratio))

for idx, filename in enumerate(files):
    image_path = os.path.join(input_folder, filename)
    base_name, _ = os.path.splitext(filename)
    split = "train" if idx < train_end else "val" if idx < val_end else "test"

    img = cv2.imread(image_path)
    if img is None:
        print(f"Hiba: nem sikerült betölteni: {filename}")
        continue

    mask = generate_plant_mask(img)

    save_img_path = os.path.join(dataset_folder, "images", split, filename)
    save_label_path = os.path.join(dataset_folder, "labels", split, base_name + ".txt")
    save_mask_path = os.path.join(mask_folder, base_name + "_mask.png")
    save_overlay_path = os.path.join(overlay_folder, base_name + "_overlay.jpg")

    # Mentés
    cv2.imwrite(save_img_path, img)
    cv2.imwrite(save_mask_path, mask)
    mask_to_yolo_seg(mask, save_label_path)
    visualize_yolo_seg(img, save_label_path, save_overlay_path)

    print(f"✅ {filename} → {split}")

# ---------- YAML fájl ----------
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

print("🎉 Kész: finomított dataset, maszkok és overlayek generálva.")
