from ultralytics import YOLO

model = YOLO(r"C:\Imi\Ai_agriculture\runs\detect\train\weights\best.pt")

result = model.train(
    data=r"C:\Imi\Ai_agriculture\weed_ai\data.yaml", epochs=300, batch=32
)
