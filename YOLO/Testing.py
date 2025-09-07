import os
import cv2
import numpy as np
from playsound import playsound
from threading import Thread
from ultralytics import YOLO
import mediapipe as mp
import math

# === Configuration ===
YOLO_MODEL_PATH = "YOLO_Drowsiness_Detection.onnx"
ALARM_SOUND = "data/alarm.mp3"
EYE_CLOSED_CLASS = "Closed-Eye"
EYE_OPEN_CLASS = "Open-Eye"
YAWN_CLASS = "Yawn"
LABELS = [EYE_CLOSED_CLASS, EYE_OPEN_CLASS, YAWN_CLASS]
EYE_FRAMES_THRESHOLD = 10
YAWN_FRAMES_THRESHOLD = 10
FPS = 30

def get_status_color(status):
    return {"Normal": (0,255,0), "Sleepy": (0,255,255), "Drowsy": (0,0,255)}.get(status, (0,255,0))

def start_alarm(sound):
    if os.path.exists(sound):
        try:
            playsound(sound)
        except Exception as e:
            print(f"[ALARM] Error playing sound: {e}")
    else:
        print(f"[ALARM] Sound file not found: {sound}")

def get_head_pitch_yaw_roll(lm, w, h):
    nose = np.array([lm[1].x*w, lm[1].y*h])
    left_eye = np.array([lm[33].x*w, lm[33].y*h])
    right_eye = np.array([lm[263].x*w, lm[263].y*h])
    eye_line = right_eye - left_eye
    roll = math.atan2(eye_line[1], eye_line[0]) * 180 / math.pi
    yaw = math.atan2(nose[0] - (left_eye[0]+right_eye[0])/2,
                     eye_line[0] if eye_line[0]!=0 else 1e-6) * 180 / math.pi
    pitch = math.atan2(nose[1] - (left_eye[1]+right_eye[1])/2,
                       eye_line[1] if eye_line[1]!=0 else 1e-6) * 180 / math.pi
    return pitch, yaw, roll

# === Load YOLO ONNX model ===
model = YOLO(YOLO_MODEL_PATH)
mp_face_mesh = mp.solutions.face_mesh

cap = cv2.VideoCapture(0)
eye_closed_count = 0
yawn_count = 0
eye_and_yawn_count = 0
alarm_on = False
prev_status = "Normal"

# For head pose, use MediaPipe
with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                           min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]

        # YOLO inference
        results_list = model.predict(rgb_frame)
        results = results_list[0]

        # MediaPipe face mesh for head pose
        head_pose = "Pitch=0 Yaw=0 Roll=0"
        pitch = yaw = roll = 0
        mp_results = face_mesh.process(rgb_frame)
        if mp_results.multi_face_landmarks:
            lm = mp_results.multi_face_landmarks[0].landmark
            pitch, yaw, roll = get_head_pitch_yaw_roll(lm, w, h)
            head_pose = f"Pitch={pitch:.1f} Yaw={yaw:.1f} Roll={roll:.1f}"

        left_eye_status = None
        right_eye_status = None
        mouth_status = "unknown"
        found_eyes = []
        found_yawn = False
        detected_classes = []
        open_probs, close_probs, yawn_probs = [], [], []

        # Loop over YOLO detections
        for box in results.boxes:
            cls_array = box.cls.cpu().numpy()
            conf_array = box.conf.cpu().numpy()
            cls_id = int(cls_array.item() if cls_array.size == 1 else cls_array[0])
            conf = float(conf_array.item() if conf_array.size == 1 else conf_array[0])
            detected_classes.append(cls_id)
            if cls_id < 0 or cls_id >= len(LABELS):
                continue
            label = LABELS[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

            # Draw bounding box - green:open, red:closed, blue:yawn
            color = (0,255,0) if label == EYE_OPEN_CLASS else (0,0,255) if label == EYE_CLOSED_CLASS else (255,0,0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # Probabilities for "Open", "Closed", "Yawn"
            if label == EYE_CLOSED_CLASS:
                found_eyes.append("closed")
                close_probs.append(conf)
            elif label == EYE_OPEN_CLASS:
                found_eyes.append("opened")
                open_probs.append(conf)
            elif label == YAWN_CLASS:
                found_yawn = True
                yawn_probs.append(conf)

        # Logic for drowsiness (similar to LSTM style)
        if found_eyes.count("closed") >= 2:
            left_eye_status = right_eye_status = "Closed"
        elif found_eyes.count("opened") >= 2:
            left_eye_status = right_eye_status = "Open"
        elif found_eyes:
            left_eye_status = right_eye_status = found_eyes[0].capitalize()
        else:
            left_eye_status = right_eye_status = "Unknown"

        if found_yawn:
            mouth_status = "Yawn"
        else:
            mouth_status = "Closed"

        # Drowsiness logic for status (like LSTM)
        if left_eye_status == "Closed" and right_eye_status == "Closed":
            eye_closed_count += 1
        else:
            eye_closed_count = 0
        if found_yawn:
            yawn_count += 1
        else:
            yawn_count = 0
        if (left_eye_status == "Closed" and right_eye_status == "Closed" and found_yawn):
            eye_and_yawn_count += 1
        else:
            eye_and_yawn_count = 0

        # Status decision (LSTM style)
        if eye_and_yawn_count >= int(0.65 * FPS):
            overall_status = "Sleepy"
        elif yawn_count >= YAWN_FRAMES_THRESHOLD:
            overall_status = "Sleepy"
        elif eye_closed_count >= EYE_FRAMES_THRESHOLD:
            overall_status = "Drowsy"
        else:
            overall_status = "Normal"

        status_color = get_status_color(overall_status)

        # --- Display info (match LSTM UI) ---
        # Status (big & colored)
        cv2.putText(frame, f"Status: {overall_status}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)
        # Eye status
        cv2.putText(frame, f"Eye: {left_eye_status}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        # Probabilities
        open_prob = np.mean(open_probs) if open_probs else 0
        close_prob = np.mean(close_probs) if close_probs else 0
        yawn_prob = np.mean(yawn_probs) if yawn_probs else 0
        cv2.putText(frame, f"Open={open_prob:.2f} Close={close_prob:.2f} Yawn={yawn_prob:.2f}", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        # Head pose
        cv2.putText(frame, head_pose, (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

        # Alarm logic
        if overall_status in ["Sleepy", "Drowsy"]:
            if not alarm_on:
                alarm_on = True
                t = Thread(target=start_alarm, args=(ALARM_SOUND,))
                t.daemon = True
                t.start()
        else:
            alarm_on = False

        cv2.imshow("Drowsiness Detection (YOLO)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()