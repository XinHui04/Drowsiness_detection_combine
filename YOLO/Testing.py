import cv2
from ultralytics import YOLO
from playsound import playsound
from threading import Thread

LABELS = ["Closed-Eye", "Open-Eye", "Yawn"]
ALARM_SOUND = "data/alarm.mp3"
EYE_FRAMES_THRESHOLD = 10
YAWN_FRAMES_THRESHOLD = 10

model = YOLO("YOLO_Drowsiness_detection.pt")

eye_closed_count = 0
yawn_count = 0
alarm_on = False

def start_alarm(sound):
    playsound(sound)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLOv8 detection with lower confidence threshold for debugging
    results = model(frame, conf=0.05)
    boxes = results[0].boxes
    detected_classes = [LABELS[int(cls)] for cls in boxes.cls.cpu().numpy()] if boxes is not None and boxes.cls is not None else []

    closed_eye_count = detected_classes.count("Closed-Eye")
    open_eye_count = detected_classes.count("Open-Eye")
    yawn_count_box = detected_classes.count("Yawn")

    # Debug: print all detections and their confidence
    if boxes is not None and len(boxes) > 0:
        for box, c, score in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy()):
            print(f"Detected: {LABELS[int(c)]} with confidence {score:.2f}")
    else:
        print("No boxes detected")

    # Status logic
    if yawn_count_box > 0:
        status = "yawn"
    elif closed_eye_count >= 2:
        status = "closed"
    elif open_eye_count >= 2:
        status = "opened"
    elif closed_eye_count == 1 and open_eye_count == 1:
        status = "partially closed"
    else:
        status = "unknown"

    # Drowsiness logic
    if status == "closed":
        eye_closed_count += 1
    else:
        eye_closed_count = 0

    if status == "yawn":
        yawn_count += 1
    else:
        yawn_count = 0

    if eye_closed_count >= EYE_FRAMES_THRESHOLD or yawn_count >= YAWN_FRAMES_THRESHOLD:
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

    # Draw detection boxes & labels
    if boxes is not None and len(boxes) > 0:
        for box, c in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy()):
            x1, y1, x2, y2 = map(int, box)
            label = LABELS[int(c)]
            color = (0, 0, 255) if label in ["Closed-Eye", "Yawn"] else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Display status and frame counters
    cv2.putText(frame, f"Status: {status}", (10, 30), cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, f"Closed frames: {eye_closed_count}/{EYE_FRAMES_THRESHOLD}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(frame, f"Yawn frames: {yawn_count}/{YAWN_FRAMES_THRESHOLD}", (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(frame, f"System: {overall_status}", (10, 130), cv2.FONT_HERSHEY_COMPLEX, 0.8, status_color, 2)

    cv2.imshow("Drowsiness Detector (YOLOv8)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()