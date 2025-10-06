from ultralytics import YOLO

# --- Modell betöltése (nano szegm. modell)
model = YOLO("yolov8n-seg.pt")

# --- Training paraméterek ---
results = model.train(
    data=r"C:\Imi\Ai_agriculture\new_test\dataset\data.yaml",  # dataset config
    epochs=10,  # több epoch, mert kevés adat van
    batch=32,  # kisebb batch → kevesebb RAM/VRAM igény
    imgsz=640,  # tile méret
    workers=8,  # Windows/AMD miatt ajánlott (megelőzi DataLoader crash-t)
    patience=15,  # early stopping, ha nincs javulás
    optimizer="Adam",  # stabilabb kevés adatnál
    lr0=0.001,  # kezdeti learning rate
    lrf=0.01,  # végső learning rate
    weight_decay=0.0005,
    augment=True,  # használjuk a beépített augmentációkat
    verbose=True,  # részletes log
    device="cpu",  # ha AMD GPU-t nem támogatja, marad CPU
)

# --- Validáció külön is futtatható ---
metrics = model.val()
print(metrics)

# --- Teszt predikció ---
# Példa: overlayeket ment a runs/segment/predict mappába
predict_results = model.predict(
    source=r"C:\Imi\Ai_agriculture\new_test\dataset\images\val", save=True, conf=0.25
)
