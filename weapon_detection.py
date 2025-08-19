from ultralytics import YOLO

# Load YOLOv8 (small version for faster inference)
model = YOLO("yolov8n.pt")  # 'n' = nano, 's' = small, 'm' = medium, 'l' = large, 'x' = extra-large

# Print model information
model.info()
