import cv2
import os
from datetime import datetime
from ultralytics import YOLO

MODEL_PATH = "runs/detect/dumping_v1/weights/best.pt"
EVIDENCE_DIR = "evidence"
os.makedirs(EVIDENCE_DIR, exist_ok=True)

print("Loading AI model...")
model = YOLO(MODEL_PATH)
print("Model loaded! Press Q to quit.")

cap = cv2.VideoCapture(0)
last_saved = None
COOLDOWN = 10
import cv2
from ultralytics import YOLO
from challan import generate_challan
import time

# Using the model file seen in your folder
model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(0)

print("🚀 SYSTEM STARTING...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # conf=0.8 stops it from detecting your face
    results = model(frame, conf=0.8)

    for r in results:
        if len(r.boxes) > 0:
            print("🚨 VIOLATION DETECTED!")
            img_path = "evidence.jpg"
            cv2.imwrite(img_path, frame)
            pdf_file = generate_challan(img_path)
            print(f"✅ PDF GENERATED: {pdf_file}")
            time.sleep(5)

    cv2.imshow("INNOVIZ 2026", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.7, verbose=False)
    result = results[0]
    boxes = result.boxes
    now = datetime.now()

    if len(boxes) > 0:
        seconds = (now - last_saved).total_seconds() if last_saved else 999
        if seconds >= COOLDOWN:
            ts = now.strftime("%Y%m%d_%H%M%S")
            img_path = f"{EVIDENCE_DIR}/dump_{ts}.jpg"
            annotated = result.plot()
            cv2.imwrite(img_path, annotated)
            last_saved = now
            print(f"SAVED! {img_path}")

    annotated_frame = result.plot()
    cv2.imshow("Dumping Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Done!")
