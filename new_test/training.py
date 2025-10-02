from ultralytics import YOLO

model = YOLO("yolov8n-seg.pt")  # vagy a választott szegmentációs modell

results = model.train(
    data=r"C:\Imi\Ai_agriculture\new_test\dataset\data.yaml", epochs=10, batch=16
)
