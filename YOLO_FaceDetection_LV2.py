# !pip install opencv-python
# !pip install YOLO
import cv2
from ultralytics import YOLO

# Load model đã train
model = YOLO("runs/detect/train2/weights/best.pt")

# Mở webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    # Vẽ bounding box
    annotated_frame = results[0].plot()

    cv2.imshow("Face Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()