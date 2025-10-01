from ultralytics import YOLO

# Modell betöltése
model = YOLO(r"C:\Imi\Ai_agriculture\runs\detect\train3\weights\best.pt")

# Predikció a teszt képekre
results = model.predict(
    source=r"C:\Imi\Ai_agriculture\weed_ai\test\images", save=True, stream=True
)

# Ha akarsz valamit csinálni az eredményekkel
for result in results:
    boxes = result.boxes  # detektált dobozok
    masks = result.masks  # ha van szegmentáció
    probs = result.probs  # osztály valószínűségek
    # ide jöhet feldolgozás
