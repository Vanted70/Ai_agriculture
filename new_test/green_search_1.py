import os
import cv2
import numpy as np
import random
import sys

# ---------- Konfiguráció ----------
base_folder = r"C:\Imi\Ai_agriculture\new_test"
input_folder = os.path.join(base_folder, "input_images")
dataset_folder = os.path.join(base_folder, "dataset")
overlay_folder = os.path.join(base_folder, "overlays")
mask_folder = os.path.join(base_folder, "masks")

os.makedirs(input_folder, exist_ok=True)
os.makedirs(overlay_folder, exist_ok=True)
os.makedirs(mask_folder, exist_ok=True)
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(dataset_folder, "images", split), exist_ok=True)
    os.makedirs(os.path.join(dataset_folder, "labels", split), exist_ok=True)

# Train/val/test arány
train_ratio, val_ratio, test_ratio = 0.7, 0.2, 0.1

# Tile vágás
tile_size = 640
overlap = 0.2
step = int(tile_size * (1 - overlap))

# HSV küszöbök
lower_green = np.array([30, 30, 30])
upper_green = np.array([90, 255, 255])

# NDGI
use_ndgi = True
ndgi_threshold = None

# CLAHE
use_clahe = True
clahe_clip = 2.0
clahe_tile = 8

# Morfológia
morph_kernel_size = 3
do_close = True
do_open = True

# Poligon
simplify_eps = 0.005
max_points = 500
min_contour_area = 20


def apply_clahe_bgr(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_tile, clahe_tile))
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)


def compute_ndgi_mask(img_bgr):
    b, g, r = cv2.split(img_bgr.astype(np.float32))
    denom = 2.0 * g + r + b + 1e-6
    ndgi = (2.0 * g - r - b) / denom
    ndgi_norm = ((ndgi - ndgi.min()) / (ndgi.max() - ndgi.min() + 1e-9) * 255).astype(
        np.uint8
    )
    if ndgi_threshold is None:
        _, th = cv2.threshold(ndgi_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return (ndgi_norm >= th).astype(np.uint8) * 255
    else:
        th_val = int(
            (ndgi_threshold - ndgi.min()) / (ndgi.max() - ndgi.min() + 1e-9) * 255
        )
        return (ndgi_norm >= th_val).astype(np.uint8) * 255


def mask_cleanup(mask):
    k = np.ones((morph_kernel_size, morph_kernel_size), np.uint8)
    if do_open:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    if do_close:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def mask_to_yolo_seg(mask, label_path, class_id=0):
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    with open(label_path, "w") as f:
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_contour_area:
                continue
            epsilon = simplify_eps * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            if len(approx) > max_points:
                idxs = np.linspace(0, len(approx) - 1, max_points, dtype=int)
                approx = approx[idxs]
            if len(approx) < 3:
                continue
            poly = []
            for point in approx:
                x, y = point[0]
                poly.append(x / w)
                poly.append(y / h)
            if len(poly) >= 6:
                f.write(str(class_id) + " " + " ".join(f"{p:.6f}" for p in poly) + "\n")
    return len(contours)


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
    print("Nincsenek képek az input mappában:", input_folder)
    sys.exit(1)

random.shuffle(files)
n = len(files)
train_end = int(n * train_ratio)
val_end = int(n * (train_ratio + val_ratio))

for idx, filename in enumerate(files):
    image_path = os.path.join(input_folder, filename)
    base = os.path.splitext(filename)[0]
    split = "train" if idx < train_end else "val" if idx < val_end else "test"

    img = cv2.imread(image_path)
    if img is None:
        continue

    h, w, _ = img.shape
    proc = apply_clahe_bgr(img) if use_clahe else img.copy()
    hsv = cv2.cvtColor(proc, cv2.COLOR_BGR2HSV)
    mask_hsv = cv2.inRange(hsv, lower_green, upper_green)

    if use_ndgi:
        mask_ndgi = compute_ndgi_mask(proc)
        mask_combined = cv2.bitwise_and(mask_hsv, mask_ndgi)
    else:
        mask_combined = mask_hsv

    mask_clean = mask_cleanup(mask_combined)
    mask_filled = cv2.morphologyEx(
        mask_clean, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
    )

    # --- Feldarabolás tile-okra ---
    for y0 in range(0, h - tile_size + 1, step):
        for x0 in range(0, w - tile_size + 1, step):
            x1, y1 = x0 + tile_size, y0 + tile_size
            tile = img[y0:y1, x0:x1]
            mask_tile = mask_filled[y0:y1, x0:x1]

            tile_name = f"{base}_{x0}_{y0}.jpg"
            save_img_path = os.path.join(dataset_folder, "images", split, tile_name)
            save_label_path = os.path.join(
                dataset_folder, "labels", split, tile_name.replace(".jpg", ".txt")
            )
            save_mask_path = os.path.join(
                mask_folder, tile_name.replace(".jpg", "_mask.png")
            )
            save_overlay_path = os.path.join(overlay_folder, tile_name)

            # mentés
            cv2.imwrite(save_img_path, tile)
            cv2.imwrite(save_mask_path, mask_tile)
            mask_to_yolo_seg(mask_tile, save_label_path)
            visualize_yolo_seg(tile, save_label_path, save_overlay_path)

print("🎉 Dataset, maszkok és overlay-ek kész tile-okra vágva.")
# YAML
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
print("YAML fájl mentve:", yaml_path)
