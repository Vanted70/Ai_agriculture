import os
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
import cv2
import folium

# ---------- Mappa beállítás ----------
base_folder = r"C:\Imi\Ai_agriculture\new_test"
mask_folder = os.path.join(base_folder, "masks_full")
label_folder = os.path.join(base_folder, "dataset_full", "labels")
input_folder = os.path.join(base_folder, "input_images")

# ---------- EXIF GPS lekérdezés ----------
def get_exif_data(image_path):
    img = Image.open(image_path)
    exif_data = img._getexif()
    if not exif_data:
        return None
    exif = {}
    for tag, value in exif_data.items():
        decoded = TAGS.get(tag, tag)
        exif[decoded] = value
    return exif


def get_gps_info(exif_data):
    gps_info = exif_data.get("GPSInfo")
    if not gps_info:
        return None
    gps_data = {}
    for key in gps_info:
        decode = GPSTAGS.get(key,key)
        gps_data[decode] = gps_info[key]

    def convert_to_degrees(value):
        d, m, s = value
        return d[0]/d[1] + m[0]/(m[1]*60) + s[0]/(s[1]*3600)

    lat = convert_to_degrees(gps_data['GPSLatitude'])
    if gps_data['GPSLatitudeRef'] != 'N':
        lat = -lat
    lon = convert_to_degrees(gps_data['GPSLongitude'])
    if gps_data['GPSLongitudeRef'] != 'E':
        lon = -lon
    return lat, lon

# ---------- YOLO címkék centroidjai ----------
def get_weed_centroids_from_yolo(label_path, img_shape):
    h, w = img_shape[:2]
    centroids = []
    if not os.path.exists(label_path):
        return centroids
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            coords = list(map(float, parts[1:]))
            xs = coords[0::2]
            ys = coords[1::2]
            cx = int(sum(xs)/len(xs) * w)
            cy = int(sum(ys)/len(ys) * h)
            centroids.append((cx, cy))
    return centroids

# ---------- Fő feldolgozás ----------
weed_coordinates = []
for filename in os.listdir(input_folder):
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    image_path = os.path.join(input_folder, filename)
    label_path_train = os.path.join(label_folder, 'train', os.path.splitext(filename)[0] + ".txt")
    label_path_val = os.path.join(label_folder, 'val', os.path.splitext(filename)[0] + ".txt")
    label_path_test = os.path.join(label_folder, 'test', os.path.splitext(filename)[0] + ".txt")

    exif = get_exif_data(image_path)
    if not exif or not exif.get('GPSInfo'):
        print(f"⚠️ Nincs GPS adat: {filename}")
        continue

    lat, lon = get_gps_info(exif)
    img = cv2.imread(image_path)

    # Próbáljuk mindhárom split címkéit
    centroids = []
    for lp in [label_path_train, label_path_val, label_path_test]:
        centroids += get_weed_centroids_from_yolo(lp, img.shape)

    # Pixel -> koordináta közelítés
    h, w, _ = img.shape
    for cx, cy in centroids:
        weed_lat = lat + (cy - h/2) * 1e-5  # finomhangolható a drónmagassággal
        weed_lon = lon + (cx - w/2) * 1e-5
        weed_coordinates.append((weed_lat, weed_lon))

# ---------- Térképes vizualizáció ----------
if weed_coordinates:
    m = folium.Map(location=weed_coordinates[0], zoom_start=18)
    for weed_lat, weed_lon in weed_coordinates:
        folium.CircleMarker(location=[weed_lat, weed_lon], radius=3, color='red').add_to(m)
    m.save(os.path.join(base_folder, "weed_map.html"))
    print(f"🎉 Térkép mentve: {os.path.join(base_folder, 'weed_map.html')}")
else:
    print("⚠️ Nem találtunk gyom koordinátákat")
