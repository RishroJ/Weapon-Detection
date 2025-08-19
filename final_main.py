from ultralytics import YOLO
import cv2
import os

# Load the YOLOv8 model
model = YOLO("yolov8n.pt")

# Video file path
video_path = "weapon _sample.mp4"
cap = cv2.VideoCapture(video_path)

# Check if the video opened correctly
if not cap.isOpened():
    print("Error: Cannot open video file.")
    exit()

# Create an output directory for captured images
output_dir = "captured_weapons"
os.makedirs(output_dir, exist_ok=True)

weapon_count = 0  # Counter for detected weapons

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break  # Exit if video ends

    # Run YOLOv8 model on the frame
    results = model(frame)

    detected = False  # Flag to check if a weapon is detected

    for result in results:
        for box in result.boxes:
            if box.conf.item() > 0.5:  # Confidence threshold
                detected = True
                
                # Get bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Draw bounding box around detected weapon
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, "Weapon", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    if detected:  # If at least one weapon is found in the frame
        weapon_count += 1
        image_filename = os.path.join(output_dir, f"weapon_detected_{weapon_count}.jpg")
        cv2.imwrite(image_filename, frame)  # Save the frame
        print(f"🔴 Weapon detected! Image saved: {image_filename}")

    # Display the frame
    cv2.imshow("Weapon Detection", frame)
    cv2.waitKey(1)  # Prevents freezing

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
