from ultralytics import YOLO
import cv2

# Load the YOLOv8 model
model = YOLO("yolov8n.pt")  # 'n' is nano (fastest); try 'yolov8s.pt' for better accuracy

# Display model details
model.info()

# Run inference on an image
image_path = "weapon_sample.jpg"
results = model(image_path, show=True)  # Detect weapons in an image

# Open webcam and detect weapons
cap = cv2.VideoCapture(0)  # Use 0 for default webcam

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLOv8 model on the frame
    results = model(frame)

    # Display results
    for r in results:
        r.show()  # Show detected frame

    # Press 'q' to exit the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Detect weapons in a video file
video_path = r"D:\Weapon detection\weapon _sample.mp4"
model.predict(source=video_path, show=True)
