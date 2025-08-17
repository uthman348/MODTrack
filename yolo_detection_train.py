from ultralytics import YOLO

# Load model configuration
model = YOLO("yolov8s.yaml")  # or 'yolov8s.yaml' for better accuracy

# Train on your dataset with the correct data.yaml path
model.train(data="/home/umusa/JMODT/data.yaml", epochs=5, imgsz=640)
