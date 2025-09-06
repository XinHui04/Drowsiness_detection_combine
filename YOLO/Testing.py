import cv2
import numpy as np
from playsound import playsound
from threading import Thread
from ultralytics import YOLO

# YOLO Details
YOLO_MODEL_PATH = "YOLO_Drowsiness_detection.pt"
ALARM_SOUND = "data/alarm.mp3"
EYE_CLOSED_CLASS = "Closed-Eye"
EYE_OPEN_CLASS = "Open-Eye"
YAWN_CLASS = "Yawn"
EYE_FRAMES_THRESHOLD = 10
YAWN_FRAMES_THRESHOLD = 10

LABELS = [EYE_CLOSED_CLASS, EYE_OPEN_CLASS, YAWN_CLASS]

# Load YOLO model
model = YOLO(YOLO_MODEL_PATH)

def start_alarm(sound):
    playsound(sound)

cap = cv2.VideoCapture(0)
eye_closed_count = 0
yawn_count = 0
eye_and_yawn_count = 0
alarm_on = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width = frame.shape[:2]
    # YOLO expects RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Inference
    results = model(rgb_frame)[0]  # results is ultralytics.engine.results.Results object

    left_eye_status = None
    right_eye_status = None
    mouth_status = "unknown"
    face_status = None

    found_eyes = []
    found_yawn = False

    # Loop over detections
    for box in results.boxes:
        cls_id = int(box.cls.cpu().numpy())
        conf = float(box.conf.cpu().numpy())
        label = LABELS[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        
        # Draw box
        color = (0, 255, 0)
        if label == EYE_CLOSED_CLASS:
            color = (0, 0, 255)
        elif label == YAWN_CLASS:
            color = (255, 0, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Logic for drowsiness
        if label == EYE_CLOSED_CLASS:
            found_eyes.append("closed")
        elif label == EYE_OPEN_CLASS:
            found_eyes.append("opened")
        elif label == YAWN_CLASS:
            found_yawn = True

    # Determine status
    if found_eyes.count("closed") >= 2:
        left_eye_status = right_eye_status = "closed"
    elif found_eyes.count("opened") >= 2:
        left_eye_status = right_eye_status = "opened"
    elif found_eyes:
        # If only one detected, assume both same
        left_eye_status = right_eye_status = found_eyes[0]
    else:
        left_eye_status = right_eye_status = "unknown"

    if found_yawn:
        mouth_status = "yawn"
    else:
        mouth_status = "closed"

    # Drowsiness logic
    if left_eye_status == "closed" and right_eye_status == "closed":
        eye_closed_count += 1
    else:
        eye_closed_count = 0

    if found_yawn:
        yawn_count += 1
    else:
        yawn_count = 0

    if (left_eye_status == "closed" and right_eye_status == "closed" and found_yawn):
        eye_and_yawn_count += 1
    else:
        eye_and_yawn_count = 0

    if (
        eye_closed_count >= EYE_FRAMES_THRESHOLD or
        yawn_count >= YAWN_FRAMES_THRESHOLD or
        eye_and_yawn_count >= EYE_FRAMES_THRESHOLD
    ):
        overall_status = "Drowsiness Alert!"
        status_color = (0, 0, 255)
        if not alarm_on:
            alarm_on = True
            t = Thread(target=start_alarm, args=(ALARM_SOUND,))
            t.daemon = True
            t.start()
    else:
        overall_status = "Normal"
        status_color = (0, 255, 0)
        alarm_on = False

    # --- Labels at top left ---
    label_y = 30
    label_gap = 35
    left_label = f"Left Eye: {left_eye_status if left_eye_status else 'unknown'}"
    right_label = f"Right Eye: {right_eye_status if right_eye_status else 'unknown'}"
    mouth_label = f"Mouth: {mouth_status}"
    status_label = f"Status: {overall_status}"

    labels_to_draw = [left_label, right_label, mouth_label, status_label]
    for i, label in enumerate(labels_to_draw):
        cv2.putText(frame, label, (10, label_y + i*label_gap), cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("Drowsiness Detector (YOLO)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
