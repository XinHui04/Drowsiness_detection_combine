import sys
import cv2
import numpy as np
import threading
from collections import deque
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton, QComboBox, QFileDialog,
    QVBoxLayout, QHBoxLayout, QWidget, QMessageBox, QSizePolicy
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap

# ======== MODEL LOADING SECTION ========
def load_yolo():
    from ultralytics import YOLO
    return YOLO("YOLO/YOLO_Drowsiness_Detection.onnx")

def load_lstm():
    from tensorflow.keras.models import load_model
    return load_model("LSTM/models/model.h5")

def load_cnn():
    from tensorflow.keras.models import load_model
    return load_model("CNN/drowsiness_cnn_model.keras")

MODEL_LOADERS = {
    "YOLO": load_yolo,
    "LSTM": load_lstm,
    "CNN": load_cnn
}

# ======== LSTM SUPPORT FUNCTIONS (from mouth_yawn_detector_lstm.py) ========
import mediapipe as mp
import math

SEQUENCE_LENGTH = 10
FPS = 30
MOUTH_INDICES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 61, 78, 95, 88, 178, 87, 14, 317, 402,
    318, 324, 308, 78
]
INNER_LIPS = [13, 14, 17, 18, 82, 312]
OUTER_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
               291, 61, 78, 95, 88, 178, 87, 14, 317, 402,
               318, 324, 308, 78]

def get_bbox(landmarks, indices, w, h, padding=5):
    # If landmarks has attribute "landmark", use it (CNN)
    if hasattr(landmarks, "landmark"):
        data = landmarks.landmark
    else:
        data = landmarks
    points = [(int(data[i].x * w), int(data[i].y * h)) for i in indices]
    x_coords, y_coords = [p[0] for p in points], [p[1] for p in points]
    x_min, y_min, x_max, y_max = min(x_coords), min(y_coords), max(x_coords), max(y_coords)
    return max(0, x_min-padding), max(0, y_min-padding), min(w, x_max+padding), min(h, y_max+padding)

def get_mouth_bbox(lm, w, h, padding_top=15, padding_bottom=8, padding_side=10):
    # Accepts either .landmark (CNN) or list (LSTM)
    if hasattr(lm, "landmark"):
        data = lm.landmark
    else:
        data = lm
    points = [(int(data[i].x*w), int(data[i].y*h)) for i in INNER_LIPS+OUTER_LIPS]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1, x2 = max(0, min(xs)-padding_side), min(w, max(xs)+padding_side)
    y1, y2 = max(0, min(ys)-padding_top), min(h, max(ys)+padding_bottom)
    return x1, y1, x2, y2

def preprocess_eye(frame, bbox):
    x1,y1,x2,y2 = bbox
    eye = frame[y1:y2, x1:x2]
    if eye.size == 0: return np.zeros(1024, dtype="float32")
    eye = cv2.resize(cv2.cvtColor(eye, cv2.COLOR_BGR2GRAY), (32,32))
    return eye.flatten().astype("float32") / 255.0

def preprocess_mouth(landmarks, w, h, indices):
    if hasattr(landmarks, "landmark"):
        data = landmarks.landmark
    else:
        data = landmarks
    feat = []
    for i in indices:
        feat.extend([data[i].x, data[i].y])
    arr = np.zeros(1024, dtype="float32")
    arr[:len(feat)] = feat
    return arr

def eye_aspect_ratio(lm, idx, w, h):
    if hasattr(lm, "landmark"):
        data = lm.landmark
    else:
        data = lm
    p = [(int(data[i].x*w), int(data[i].y*h)) for i in idx]
    A = np.linalg.norm(np.array(p[1])-np.array(p[5]))
    B = np.linalg.norm(np.array(p[2])-np.array(p[4]))
    C = np.linalg.norm(np.array(p[0])-np.array(p[3]))
    return (A+B)/(2.0*C)

def compute_yawn_ratio(lm, w, h):
    try:
        if hasattr(lm, "landmark"):
            data = lm.landmark
        else:
            data = lm
        verticals = [
            abs((data[13].y - data[14].y)*h),
            abs((data[17].y - data[18].y)*h),
            abs((data[82].y - data[312].y)*h)
        ]
        left = data[61].x * w
        right = data[291].x * w
        horizontal = max(abs(right-left), 1e-6)
        return np.array([np.mean(verticals)/horizontal], dtype=np.float32)
    except:
        return np.array([0.0], dtype=np.float32)

def get_head_pitch_yaw_roll(lm, w, h):
    if hasattr(lm, "landmark"):
        data = lm.landmark
    else:
        data = lm
    nose = np.array([data[1].x*w, data[1].y*h])
    left_eye = np.array([data[33].x*w, data[33].y*h])
    right_eye = np.array([data[263].x*w, data[263].y*h])
    eye_line = right_eye - left_eye
    roll = math.atan2(eye_line[1], eye_line[0]) * 180 / math.pi
    yaw = math.atan2(nose[0] - (left_eye[0]+right_eye[0])/2, eye_line[0] if eye_line[0]!=0 else 1e-6) * 180 / math.pi
    pitch = math.atan2(nose[1] - (left_eye[1]+right_eye[1])/2, eye_line[1] if eye_line[1]!=0 else 1e-6) * 180 / math.pi
    return pitch, yaw, roll

# ======== CNN SUPPORT FUNCTIONS (from drowsiness_mouth_detector.py) ========
def crop_eye(frame, landmarks, indices, w, h):
    pts = [(int(landmarks.landmark[idx].x * w), int(landmarks.landmark[idx].y * h)) for idx in indices]
    x_min = max(min(p[0] for p in pts)-3, 0)
    x_max = min(max(p[0] for p in pts)+3, w)
    y_min = max(min(p[1] for p in pts)-3, 0)
    y_max = min(max(p[1] for p in pts)+3, h)
    eye_roi = frame[y_min:y_max, x_min:x_max]
    return eye_roi, (x_min, y_min, x_max, y_max)

def crop_mouth(frame, landmarks, w, h):
    mouth_indices = list(range(61, 79)) + list(range(291, 309))
    mouth_points = [(int(landmarks.landmark[idx].x * w), int(landmarks.landmark[idx].y * h)) for idx in mouth_indices]
    x_min = min(p[0] for p in mouth_points)
    x_max = max(p[0] for p in mouth_points)
    y_min = min(p[1] for p in mouth_points)
    y_max = max(p[1] for p in mouth_points)
    x_min = max(x_min-5, 0)
    x_max = min(x_max+5, w)
    y_min = max(y_min-5, 0)
    y_max = min(y_max+5, h)
    mouth_roi = frame[y_min:y_max, x_min:x_max]
    return mouth_roi, (x_min, y_min, x_max, y_max)

def is_mouth_open(mouth_img):
    if mouth_img is None or mouth_img.size == 0:
        return False
    gray = cv2.cvtColor(mouth_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        max_cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(max_cnt)
        return area > 100
    return False


def run_yolo(frame, model):
    # (see previous cell for full content, unchanged)
    # ... already implemented as in my earlier code ...
    import mediapipe as mp
    import math
    EYE_CLOSED_CLASS = "Closed-Eye"
    EYE_OPEN_CLASS = "Open-Eye"
    YAWN_CLASS = "Yawn"
    LABELS = [EYE_CLOSED_CLASS, EYE_OPEN_CLASS, YAWN_CLASS]
    FPS = 30

    if not hasattr(run_yolo, "eye_closed_count"):
        run_yolo.eye_closed_count = 0
        run_yolo.yawn_count = 0
        run_yolo.eye_and_yawn_count = 0
        run_yolo.prev_status = "Normal"

    mp_face_mesh = mp.solutions.face_mesh
    # face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5, use_gpu=False)
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        static_image_mode=False
    )
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = frame.shape[:2]
    results_list = model.predict(rgb_frame)
    results = results_list[0]
    mp_results = face_mesh.process(rgb_frame)

    pitch = yaw = roll = 0
    lm = None
    if mp_results.multi_face_landmarks:
        lm = mp_results.multi_face_landmarks[0].landmark
        nose = np.array([lm[1].x*w, lm[1].y*h])
        left_eye = np.array([lm[33].x*w, lm[33].y*h])
        right_eye = np.array([lm[263].x*w, lm[263].y*h])
        eye_line = right_eye - left_eye
        roll = math.atan2(eye_line[1], eye_line[0]) * 180 / math.pi
        yaw = math.atan2(nose[0] - (left_eye[0]+right_eye[0])/2, eye_line[0] if eye_line[0]!=0 else 1e-6) * 180 / math.pi
        pitch = math.atan2(nose[1] - (left_eye[1]+right_eye[1])/2, eye_line[1] if eye_line[1]!=0 else 1e-6) * 180 / math.pi

    left_eye_status = None
    right_eye_status = None
    mouth_status = "unknown"
    found_eyes = []
    found_yawn = False
    open_probs, close_probs, yawn_probs = [], [], []

    for box in results.boxes:
        cls_array = box.cls.cpu().numpy()
        conf_array = box.conf.cpu().numpy()
        cls_id = int(cls_array.item() if cls_array.size == 1 else cls_array[0])
        conf = float(conf_array.item() if conf_array.size == 1 else conf_array[0])
        if cls_id < 0 or cls_id >= len(LABELS):
            continue
        label = LABELS[cls_id]
        if label == EYE_CLOSED_CLASS:
            found_eyes.append("closed")
            close_probs.append(conf)
        elif label == EYE_OPEN_CLASS:
            found_eyes.append("opened")
            open_probs.append(conf)
        elif label == YAWN_CLASS:
            found_yawn = True
            yawn_probs.append(conf)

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

    # Drowsiness logic for status
    if left_eye_status == "Closed" and right_eye_status == "Closed":
        run_yolo.eye_closed_count += 1
    else:
        run_yolo.eye_closed_count = 0
    if found_yawn:
        run_yolo.yawn_count += 1
    else:
        run_yolo.yawn_count = 0
    if (left_eye_status == "Closed" and right_eye_status == "Closed" and found_yawn):
        run_yolo.eye_and_yawn_count += 1
    else:
        run_yolo.eye_and_yawn_count = 0
    if run_yolo.eye_and_yawn_count >= int(0.65 * FPS):
        overall_status = "Sleepy"
    elif run_yolo.yawn_count >= 10:
        overall_status = "Sleepy"
    elif run_yolo.eye_closed_count >= 10:
        overall_status = "Drowsy"
    else:
        overall_status = "Normal"
    open_prob = np.mean(open_probs) if open_probs else 0
    close_prob = np.mean(close_probs) if close_probs else 0
    yawn_prob = np.mean(yawn_probs) if yawn_probs else 0
    return frame, overall_status, left_eye_status, right_eye_status, mouth_status, open_prob, close_prob, yawn_prob, (pitch, yaw, roll), lm

def run_lstm(frame, model):
    # Based on mouth_yawn_detector_lstm.py
    import mediapipe as mp
    mp_face_mesh = mp.solutions.face_mesh
    if not hasattr(run_lstm, "SEQ_BUFFER"):
        run_lstm.SEQ_BUFFER = deque(maxlen=SEQUENCE_LENGTH)
        run_lstm.last_probs = [0.0, 0.0, 0.0]
        run_lstm.prev_status = "Normal"
        run_lstm.frame_closed = 0
        run_lstm.frame_partial = 0
        run_lstm.consec_yawn = 0
        run_lstm.yawn_history = deque(maxlen=5)

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                      min_detection_confidence=0.5, min_tracking_confidence=0.5)
    results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    # open_prob = close_prob = yawn_prob = 0
    pitch = yaw = roll = 0
    prob_open = 0.0
    prob_close = 0.0
    prob_yawn = 0.0
    left_eye_status = right_eye_status = "Unknown"
    mouth_status = "Closed"
    overall_status = "Normal"
    lm = None
    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0].landmark

        # Feature extraction as in your LSTM
        left_eye_idx = [33,160,158,133,153,144]
        right_eye_idx = [362,385,387,263,373,380]
        lx_min, ly_min, lx_max, ly_max = get_bbox(lm, left_eye_idx, w, h)
        rx_min, ry_min, rx_max, ry_max = get_bbox(lm, right_eye_idx, w, h)
        left_eye = preprocess_eye(frame, (lx_min, ly_min, lx_max, ly_max))
        right_eye = preprocess_eye(frame, (rx_min, ry_min, rx_max, ry_max))
        ear_avg = (eye_aspect_ratio(lm, left_eye_idx, w, h) + eye_aspect_ratio(lm, right_eye_idx, w, h))/2
        eyes_feat = np.concatenate([ (left_eye+right_eye)/2, [ear_avg] ])
        mouth_feat = np.concatenate([preprocess_mouth(lm, w, h, MOUTH_INDICES), compute_yawn_ratio(lm, w, h)])
        features = np.concatenate([eyes_feat, mouth_feat])
        run_lstm.SEQ_BUFFER.append(features)

        if len(run_lstm.SEQ_BUFFER) == SEQUENCE_LENGTH:
            seq = np.array(run_lstm.SEQ_BUFFER)[None, ...]
            probs = model.predict(seq, verbose=0)[0]
        else:
            probs = run_lstm.last_probs
        run_lstm.last_probs = probs
        prob_open_lstm, prob_close_lstm, prob_yawn_lstm = probs
        pitch, yaw, roll = get_head_pitch_yaw_roll(lm, w, h)

        # EAR calculation
        EAR = ear_avg
        # Eye status
        EAR_MIN_CLOSED = 0.12
        EAR_PARTIAL   = 0.22
        EAR_MAX_OPEN  = 0.28

        #Eye calculation with pitch-adjusted thresholds
        pitch_adj = 0.0
        if pitch > 15:      # looking down
            pitch_adj = -0.02
        elif pitch < -10:   # looking up
            pitch_adj = +0.02

        EAR_MIN_CLOSED += pitch_adj
        EAR_PARTIAL    += pitch_adj
        EAR_MAX_OPEN   += pitch_adj

        # Normalize EAR into probs
        ear_norm = np.clip((EAR - EAR_MIN_CLOSED) / (EAR_MAX_OPEN - EAR_MIN_CLOSED), 0, 1)
        prob_open_ear  = ear_norm
        prob_close_ear = 1.0 - ear_norm

        # yawn_ratio = compute_yawn_ratio(lm, w, h)[0]
        yawn_ratio = compute_yawn_ratio(lm, w, h)
        run_lstm.yawn_history.append(yawn_ratio)
        if len(run_lstm.yawn_history) > FPS:
            run_lstm.yawn_history.popleft()
        yawn_smoothed = np.mean(run_lstm.yawn_history)
        yawn_min = 0.0   # lower baseline
        yawn_max = 0.35   # allow wider range
        yawn_thresh = 0.45  # threshold for deciding "Yawn"
        yawn_ratio_clamped = np.clip(yawn_smoothed, yawn_min, yawn_max)
        yawn_scaled = (yawn_ratio_clamped - yawn_min) / (yawn_max - yawn_min)
        is_mouth_open = yawn_ratio > 0.32   # empirical threshold, can adjust
        if not is_mouth_open:
            yawn_scaled = 0.0
        
        yawn_adj = 1.0
        if abs(pitch) > 20 or abs(yaw) > 20:
            yawn_adj = 1.2
        yawn_scaled /= yawn_adj

        weight_lstm = 0.4
        weight_ear  = 0.6

        prob_open  = weight_lstm * prob_open_lstm  + weight_ear * prob_open_ear
        prob_close = weight_lstm * prob_close_lstm + weight_ear * prob_close_ear
        prob_yawn  = weight_lstm * prob_yawn_lstm  + weight_ear * yawn_scaled

        if EAR < EAR_MIN_CLOSED:
            eye_status = "Closed"
        elif EAR < EAR_PARTIAL:
            eye_status = "Partially Open"
        else:
            eye_status = "Open"
        if EAR < EAR_MIN_CLOSED:
            run_lstm.frame_closed += 1
        else:
            run_lstm.frame_closed = 0
        if eye_status == "Partially Open":
            run_lstm.frame_partial += 1
        else:
            run_lstm.frame_partial = 0
        if prob_yawn > yawn_thresh:
            run_lstm.consec_yawn += 1
        else:
            run_lstm.consec_yawn = max(0, run_lstm.consec_yawn - 1)
        if run_lstm.consec_yawn >= int(0.65 * FPS):
            overall_status = "Sleepy"
        elif run_lstm.frame_partial >= int(1.0 * FPS):
            overall_status = "Sleepy"
        elif run_lstm.frame_closed >= int(1.0 * FPS):
            overall_status = "Drowsy"
        else:
            overall_status = "Normal"
        left_eye_status = right_eye_status = eye_status
        mouth_status = "Yawn" if prob_yawn > yawn_thresh else "Closed"
    return frame, overall_status, left_eye_status, right_eye_status, mouth_status, prob_open, prob_close, prob_yawn, (pitch, yaw, roll), lm

def run_cnn(frame, model):
    import mediapipe as mp
    from keras.preprocessing.image import img_to_array
    IMG_SIZE = 145
    LABELS = ["Closed-Eye", "Open-Eye", "Yawn"]
    EYE_CLOSED_CLASS = "Closed-Eye"
    EYE_OPEN_CLASS = "Open-Eye"
    YAWN_CLASS = "Yawn"
    eye_closed_count = getattr(run_cnn, "eye_closed_count", 0)
    yawn_count = getattr(run_cnn, "yawn_count", 0)
    eye_and_yawn_count = getattr(run_cnn, "eye_and_yawn_count", 0)
    alarm_on = getattr(run_cnn, "alarm_on", False)

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
    height, width = frame.shape[:2]
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    left_eye_status, right_eye_status, mouth_status, face_status = None, None, "unknown", None
    open_prob = close_prob = yawn_prob = 0
    pitch = yaw = roll = 0
    landmarks = None
    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0]
        left_eye_indices = [33, 133, 160, 159, 158, 144, 145, 153, 154, 155]
        right_eye_indices = [263, 362, 387, 386, 385, 373, 374, 380, 381, 382]

        # Left eye
        left_eye_img, _ = crop_eye(frame, landmarks, left_eye_indices, width, height)
        if left_eye_img is not None and left_eye_img.size > 0:
            try:
                eye_img = cv2.resize(left_eye_img, (IMG_SIZE, IMG_SIZE))
                eye_img = eye_img.astype('float32') / 255.0
                eye_img = img_to_array(eye_img)
                eye_img = np.expand_dims(eye_img, axis=0)
                pred = model.predict(eye_img, verbose=0)
                pred_label = LABELS[np.argmax(pred)]
                if pred_label == EYE_CLOSED_CLASS:
                    left_eye_status = "Closed"
                    close_prob = float(pred[0][0])
                elif pred_label == EYE_OPEN_CLASS:
                    left_eye_status = "Open"
                    open_prob = float(pred[0][1])
                else:
                    left_eye_status = "Unknown"
            except:
                left_eye_status = "Unknown"
        # Right eye
        right_eye_img, _ = crop_eye(frame, landmarks, right_eye_indices, width, height)
        if right_eye_img is not None and right_eye_img.size > 0:
            try:
                eye_img = cv2.resize(right_eye_img, (IMG_SIZE, IMG_SIZE))
                eye_img = eye_img.astype('float32') / 255.0
                eye_img = img_to_array(eye_img)
                eye_img = np.expand_dims(eye_img, axis=0)
                pred = model.predict(eye_img, verbose=0)
                pred_label = LABELS[np.argmax(pred)]
                if pred_label == EYE_CLOSED_CLASS:
                    right_eye_status = "Closed"
                    close_prob = float(pred[0][0])
                elif pred_label == EYE_OPEN_CLASS:
                    right_eye_status = "Open"
                    open_prob = float(pred[0][1])
                else:
                    right_eye_status = "Unknown"
            except:
                right_eye_status = "Unknown"
        # Mouth
        mouth_img, _ = crop_mouth(frame, landmarks, width, height)
        mouth_open = is_mouth_open(mouth_img)
        # Whole face crop for face_status
        xs = [int(lm.x * width) for lm in landmarks.landmark]
        ys = [int(lm.y * height) for lm in landmarks.landmark]
        x_min = max(min(xs)-10, 0)
        x_max = min(max(xs)+10, width)
        y_min = max(min(ys)-10, 0)
        y_max = min(max(ys)+10, height)
        face_img = frame[y_min:y_max, x_min:x_max]
        if face_img.size > 0:
            try:
                resized_face = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
                face_arr = resized_face.astype('float32') / 255.0
                face_arr = img_to_array(face_arr)
                face_arr = np.expand_dims(face_arr, axis=0)
                pred = model.predict(face_arr, verbose=0)
                face_status = LABELS[np.argmax(pred)]
                yawn_prob = float(pred[0][2])
            except:
                face_status = "unknown"
        if face_status == YAWN_CLASS or mouth_open:
            mouth_status = "Yawn"
        else:
            mouth_status = "Closed"
        # Drowsiness logic
        if left_eye_status == "Closed" and right_eye_status == "Closed":
            eye_closed_count += 1
        else:
            eye_closed_count = 0
        if face_status == YAWN_CLASS or mouth_open:
            yawn_count += 1
        else:
            yawn_count = 0
        if (left_eye_status == "Closed" and right_eye_status == "Closed" and (face_status == YAWN_CLASS or mouth_open)):
            eye_and_yawn_count += 1
        else:
            eye_and_yawn_count = 0
        if (
            eye_closed_count >= 10 or
            yawn_count >= 10 or
            eye_and_yawn_count >= 10
        ):
            overall_status = "Sleepy"
        else:
            overall_status = "Normal"
        run_cnn.eye_closed_count = eye_closed_count
        run_cnn.yawn_count = yawn_count
        run_cnn.eye_and_yawn_count = eye_and_yawn_count
    else:
        left_eye_status = right_eye_status = "Unknown"
        mouth_status = "Unknown"
        overall_status = "Normal"
    return frame, overall_status, left_eye_status, right_eye_status, mouth_status, open_prob, close_prob, yawn_prob, (pitch, yaw, roll), landmarks

    # Based on drowsiness_mouth_detector.py
    import mediapipe as mp
    from keras.preprocessing.image import img_to_array
    IMG_SIZE = 145
    LABELS = ["Closed-Eye", "Open-Eye", "Yawn"]
    EYE_CLOSED_CLASS = "Closed-Eye"
    EYE_OPEN_CLASS = "Open-Eye"
    YAWN_CLASS = "Yawn"
    eye_closed_count = getattr(run_cnn, "eye_closed_count", 0)
    yawn_count = getattr(run_cnn, "yawn_count", 0)
    eye_and_yawn_count = getattr(run_cnn, "eye_and_yawn_count", 0)
    alarm_on = getattr(run_cnn, "alarm_on", False)

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
    height, width = frame.shape[:2]
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    left_eye_status, right_eye_status, mouth_status, face_status = None, None, "unknown", None
    open_prob = close_prob = yawn_prob = 0
    pitch = yaw = roll = 0
    landmarks = None
    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0]
        left_eye_indices = [33, 133, 160, 159, 158, 144, 145, 153, 154, 155]
        right_eye_indices = [263, 362, 387, 386, 385, 373, 374, 380, 381, 382]

        # Left eye
        left_eye_img, _ = crop_eye(frame, landmarks, left_eye_indices, width, height)
        if left_eye_img is not None and left_eye_img.size > 0:
            try:
                eye_img = cv2.resize(left_eye_img, (IMG_SIZE, IMG_SIZE))
                eye_img = eye_img.astype('float32') / 255.0
                eye_img = img_to_array(eye_img)
                eye_img = np.expand_dims(eye_img, axis=0)
                pred = model.predict(eye_img, verbose=0)
                pred_label = LABELS[np.argmax(pred)]
                if pred_label == EYE_CLOSED_CLASS:
                    left_eye_status = "Closed"
                    close_prob = float(pred[0][0])
                elif pred_label == EYE_OPEN_CLASS:
                    left_eye_status = "Open"
                    open_prob = float(pred[0][1])
                else:
                    left_eye_status = "Unknown"
            except:
                left_eye_status = "Unknown"
        # Right eye
        right_eye_img, _ = crop_eye(frame, landmarks, right_eye_indices, width, height)
        if right_eye_img is not None and right_eye_img.size > 0:
            try:
                eye_img = cv2.resize(right_eye_img, (IMG_SIZE, IMG_SIZE))
                eye_img = eye_img.astype('float32') / 255.0
                eye_img = img_to_array(eye_img)
                eye_img = np.expand_dims(eye_img, axis=0)
                pred = model.predict(eye_img, verbose=0)
                pred_label = LABELS[np.argmax(pred)]
                if pred_label == EYE_CLOSED_CLASS:
                    right_eye_status = "Closed"
                    close_prob = float(pred[0][0])
                elif pred_label == EYE_OPEN_CLASS:
                    right_eye_status = "Open"
                    open_prob = float(pred[0][1])
                else:
                    right_eye_status = "Unknown"
            except:
                right_eye_status = "Unknown"
        # Mouth
        mouth_img, _ = crop_mouth(frame, landmarks, width, height)
        mouth_open = is_mouth_open(mouth_img)
        # Whole face crop for face_status
        xs = [int(lm.x * width) for lm in landmarks.landmark]
        ys = [int(lm.y * height) for lm in landmarks.landmark]
        x_min = max(min(xs)-10, 0)
        x_max = min(max(xs)+10, width)
        y_min = max(min(ys)-10, 0)
        y_max = min(max(ys)+10, height)
        face_img = frame[y_min:y_max, x_min:x_max]
        if face_img.size > 0:
            try:
                resized_face = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
                face_arr = resized_face.astype('float32') / 255.0
                face_arr = img_to_array(face_arr)
                face_arr = np.expand_dims(face_arr, axis=0)
                pred = model.predict(face_arr, verbose=0)
                face_status = LABELS[np.argmax(pred)]
                yawn_prob = float(pred[0][2])
            except:
                face_status = "unknown"
        if face_status == YAWN_CLASS or mouth_open:
            mouth_status = "Yawn"
        else:
            mouth_status = "Closed"
        # Drowsiness logic
        if left_eye_status == "Closed" and right_eye_status == "Closed":
            eye_closed_count += 1
        else:
            eye_closed_count = 0
        if face_status == YAWN_CLASS or mouth_open:
            yawn_count += 1
        else:
            yawn_count = 0
        if (left_eye_status == "Closed" and right_eye_status == "Closed" and (face_status == YAWN_CLASS or mouth_open)):
            eye_and_yawn_count += 1
        else:
            eye_and_yawn_count = 0
        if (
            eye_closed_count >= 10 or
            yawn_count >= 10 or
            eye_and_yawn_count >= 10
        ):
            overall_status = "Sleepy"
        else:
            overall_status = "Normal"
        run_cnn.eye_closed_count = eye_closed_count
        run_cnn.yawn_count = yawn_count
        run_cnn.eye_and_yawn_count = eye_and_yawn_count
    else:
        left_eye_status = right_eye_status = "Unknown"
        mouth_status = "Unknown"
        overall_status = "Normal"
    return frame, overall_status, left_eye_status, right_eye_status, mouth_status, open_prob, close_prob, yawn_prob, (pitch, yaw, roll), landmarks

MODEL_FUNCS = {
    "YOLO": run_yolo,
    "LSTM": run_lstm,
    "CNN": run_cnn
}

def draw_status(frame, left_eye, right_eye, mouth, open_prob, close_prob, yawn_prob, head_pose, lm=None):
    h, w = frame.shape[:2]
    # color = {"Normal": (0,255,0), "Sleepy": (0,255,255), "Drowsy": (0,0,255)}.get(status, (255,255,255))
    # cv2.putText(frame, f"Status: {status}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(frame, f"Left Eye: {left_eye}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    cv2.putText(frame, f"Right Eye: {right_eye}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    cv2.putText(frame, f"Mouth: {mouth}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    cv2.putText(frame, f"Open={open_prob:.2f} Close={close_prob:.2f} Yawn={yawn_prob:.2f}", (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,255,255), 2)
    cv2.putText(frame, f"Pitch={head_pose[0]:.1f} Yaw={head_pose[1]:.1f} Roll={head_pose[2]:.1f}", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,255,255), 2)
    if lm is not None:
        LEFT_EYE_IDX  = [33, 160, 158, 133, 153, 144]
        RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
        # Left eye
        lx1, ly1, lx2, ly2 = get_bbox(lm, LEFT_EYE_IDX, w, h, padding=5)
        cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (0, 255, 255), 2)
        # Right eye
        rx1, ry1, rx2, ry2 = get_bbox(lm, RIGHT_EYE_IDX, w, h, padding=5)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)
        # Mouth
        mx1, my1, mx2, my2 = get_mouth_bbox(lm, w, h)
        cv2.rectangle(frame, (mx1, my1), (mx2, my2), (255, 0, 0), 2)
    return frame

# def draw_status(frame, lm=None):
#     if lm is not None:
#         h, w = frame.shape[:2]
#         LEFT_EYE_IDX  = [33, 160, 158, 133, 153, 144]
#         RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
#         # Left eye
#         lx1, ly1, lx2, ly2 = get_bbox(lm, LEFT_EYE_IDX, w, h, padding=5)
#         cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (0, 255, 255), 2)
#         # Right eye
#         rx1, ry1, rx2, ry2 = get_bbox(lm, RIGHT_EYE_IDX, w, h, padding=5)
#         cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)
#         # Mouth
#         mx1, my1, mx2, my2 = get_mouth_bbox(lm, w, h)
#         cv2.rectangle(frame, (mx1, my1), (mx2, my2), (255, 0, 0), 2)
#     return frame

# ======= InfoPanel and CameraWidget (unchanged, from previous) =======
class InfoPanel(QLabel):
    def __init__(self):
        super().__init__()
        self.setMinimumWidth(350)
        self.setStyleSheet(
            "background-color: white; border: 1px solid #333; padding: 16px;"
        )
        self.setTextFormat(Qt.RichText)
        self.setAlignment(Qt.AlignTop)

    def set_info(self, status, left_eye, right_eye, mouth, open_prob, close_prob, yawn_prob, head_pose):
        color = {"Normal": "#4CAF50", "Sleepy": "#FFC107", "Drowsy": "#F44336"}.get(status, "#333")
        title = f"<span style='font-size:22px;font-weight:600;color:{color};'>Drowsiness Detector</span>"
        if head_pose is None or not hasattr(head_pose, "__getitem__"):
            head_pose = (0.0, 0.0, 0.0)
        html = (
            f"{title}"
            f"<hr style='border:1px solid #4CAF50;'>"
            f"<p><b>Status:</b> <span style='color:{color};'>{status}</span></p>"
            f"<p><b>Left Eye:</b> {left_eye}</p>"
            f"<p><b>Right Eye:</b> {right_eye}</p>"
            f"<p><b>Mouth:</b> {mouth}</p>"
            f"<p><b>Open Prob:</b> {open_prob:.2f}</p>"
            f"<p><b>Close Prob:</b> {close_prob:.2f}</p>"
            f"<p><b>Yawn Prob:</b> {yawn_prob:.2f}</p>"
            f"<p><b>Pitch:</b> {head_pose[0]:.1f} | <b>Yaw:</b> {head_pose[1]:.1f} | <b>Roll:</b> {head_pose[2]:.1f}</p>"
            f"<hr style='border:1px solid #4CAF50;'>"
        )
        self.setText(html)

class CameraWidget(QLabel):
    def __init__(self):
        super().__init__()
        self.setFixedSize(640, 480)
        self.setStyleSheet("border: 2px solid #333; background: #222;")
        self.setAlignment(Qt.AlignCenter)

    def update_image(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        q_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img).scaled(self.size(), Qt.KeepAspectRatio)
        self.setPixmap(pixmap)

# ======= DetectionThread (unchanged except you might want to connect update_frame slot) =======
class DetectionThread(QThread):
    update_status = pyqtSignal(str)
    update_info = pyqtSignal(object, object, object, object, float, float, float, object)
    update_frame = pyqtSignal(np.ndarray)
    def __init__(self, model_func, input_type, model, input_path=None):
        super().__init__()
        self.model_func = model_func
        self.model = model
        self.input_type = input_type
        self.input_path = input_path

    def run(self):
        if self.input_type == "Webcam":
            cap = cv2.VideoCapture(0)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame, status, left_eye, right_eye, mouth, open_prob, close_prob, yawn_prob, head_pose, lm = self.model_func(frame, self.model)
                frame = draw_status(
                    frame, 
                    left_eye, 
                    right_eye, 
                    mouth, 
                    open_prob, 
                    close_prob, 
                    yawn_prob, 
                    head_pose, 
                    lm=lm
                )
                self.update_info.emit(status, left_eye, right_eye, mouth,
                                    open_prob, close_prob, yawn_prob, head_pose)
                self.update_frame.emit(frame)

                # frame, status, left_eye, right_eye, mouth, open_prob, close_prob, yawn_prob, head_pose, lm = self.model_func(frame, self.model)
                # # frame, status, left_eye, right_eye, mouth, open_prob, close_prob, yawn_prob, head_pose, lm = self.model_func(frame, self.model)
                # frame = draw_status(frame, lm=lm)
                # self.update_info.emit(status, left_eye, right_eye, mouth, open_prob, close_prob, yawn_prob, head_pose)
                # # self.update_status.emit(status)
                # self.update_info.emit(status, left_eye, right_eye, mouth,
                #                     open_prob, close_prob, yawn_prob, head_pose)
                # frame = draw_status(frame, lm=lm)
                # # self.update_frame.emit(frame)
                # self.update_info.emit(status, left_eye, right_eye, mouth, open_prob, close_prob, yawn_prob, head_pose)
                # self.update_frame.emit(frame)
                # self.update_info.emit(status, left_eye, right_eye, mouth, open_prob, close_prob, yawn_prob, head_pose)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            cap.release()
        elif self.input_type == "Video":
            cap = cv2.VideoCapture(self.input_path)
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame, status, left_eye, right_eye, mouth, open_prob, close_prob, yawn_prob, head_pose, _ = self.model_func(frame, self.model)
                self.update_frame.emit(frame)
                self.update_info.emit(status, left_eye, right_eye, mouth, open_prob, close_prob, yawn_prob, head_pose)
                if cv2.waitKey(30) & 0xFF == ord('q'):
                    break
            cap.release()
        elif self.input_type == "Photo":
            frame = cv2.imread(self.input_path)
            frame, status, left_eye, right_eye, mouth, open_prob, close_prob, yawn_prob, head_pose, _ = self.model_func(frame, self.model)
            self.update_frame.emit(frame)
            self.update_info.emit(status, left_eye, right_eye, mouth, open_prob, close_prob, yawn_prob, head_pose)

# ============= MainWindow =============
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Drowsiness Detection System")
        self.setGeometry(100, 100, 1100, 650)
        self.setStyleSheet("background-color: #f8f8f8; font-family: Arial;")

        # Top controls
        self.model_combo = QComboBox()
        self.model_combo.addItems(["YOLO", "LSTM", "CNN"])
        self.input_combo = QComboBox()
        self.input_combo.addItems(["Webcam", "Video", "Photo"])
        self.file_button = QPushButton("Choose File")
        self.file_button.setEnabled(False)
        self.start_button = QPushButton("Start Detection")

        top_controls = QHBoxLayout()
        top_controls.addWidget(QLabel("Model:"))
        top_controls.addWidget(self.model_combo)
        top_controls.addSpacing(12)
        top_controls.addWidget(QLabel("Input:"))
        top_controls.addWidget(self.input_combo)
        top_controls.addSpacing(12)
        top_controls.addWidget(self.file_button)
        top_controls.addSpacing(12)
        top_controls.addWidget(self.start_button)
        top_controls.addStretch(1)
        top_controls_widget = QWidget()
        top_controls_widget.setLayout(top_controls)

        # Camera/video/photo display
        self.cam_widget = CameraWidget()

        # Info panel
        self.info_panel = InfoPanel()
        self.info_panel.set_info(
            status="Normal",
            left_eye="Unknown",
            right_eye="Unknown",
            mouth="Unknown",
            open_prob=0.0,
            close_prob=0.0,
            yawn_prob=0.0,
            head_pose=(0.0, 0.0, 0.0)
        )

        # Main horizontal layout
        main_layout = QHBoxLayout()
        main_layout.addWidget(self.cam_widget)
        main_layout.addWidget(self.info_panel)
        main_layout.setStretch(0, 2)
        main_layout.setStretch(1, 1)
        central = QWidget()
        central.setLayout(main_layout)

        # Main vertical layout
        v_layout = QVBoxLayout()
        v_layout.addWidget(top_controls_widget)
        v_layout.addWidget(central)
        wrapper = QWidget()
        wrapper.setLayout(v_layout)
        self.setCentralWidget(wrapper)

        # Connections
        self.input_combo.currentTextChanged.connect(self.on_input_change)
        self.file_button.clicked.connect(self.choose_file)
        self.start_button.clicked.connect(self.start_detection)
        self.file_path = None

        self.loaded_models = {}
        self.thread = None

    def on_input_change(self, text):
        self.file_button.setEnabled(text in ["Video", "Photo"])
        self.file_path = None

    def choose_file(self):
        if self.input_combo.currentText() == "Video":
            file_filter = "Video Files (*.mp4 *.avi *.mov)"
        else:
            file_filter = "Image Files (*.jpg *.jpeg *.png)"
        fname, _ = QFileDialog.getOpenFileName(self, "Select File", "", file_filter)
        if fname:
            self.file_path = fname
            # Show the image or first frame of video immediately
            if self.input_combo.currentText() == "Photo":
                frame = cv2.imread(fname)
                if frame is not None:
                    self.cam_widget.update_image(frame)
            elif self.input_combo.currentText() == "Video":
                cap = cv2.VideoCapture(fname)
                ret, frame = cap.read()
                cap.release()
                if ret and frame is not None:
                    self.cam_widget.update_image(frame)

    def start_detection(self):
        model_name = self.model_combo.currentText()
        input_type = self.input_combo.currentText()
        model_func = MODEL_FUNCS[model_name]
        input_path = self.file_path if input_type in ["Video", "Photo"] else None

        if input_type in ["Video", "Photo"] and not input_path:
            QMessageBox.warning(self, "Input Required", "Please select a file.")
            return

        # if model_name not in self.loaded_models:
        #     self.info_panel.set_info("Loading...", "","","",0,0,0,(0,0,0))
        #     QApplication.processEvents()
        #     try:
        #         self.loaded_models[model_name] = MODEL_LOADERS[model_name]()
        #     except Exception as e:
        #         QMessageBox.warning(self, "Model Load Error", f"Failed to load {model_name} model:\n{e}")
        #         return
        # model = self.loaded_models[model_name]

        # if self.thread and self.thread.isRunning():
        #     self.thread.terminate()

        # self.thread = DetectionThread(model_func, input_type, model, input_path)
        # self.thread.update_info.connect(self.info_panel.set_info)
        # self.thread.update_frame.connect(self.cam_widget.update_image)
        # self.thread.start()
        if model_name not in self.loaded_models:
            self.info_panel.set_info("Loading...", "", "", "", 0, 0, 0, (0.0, 0.0, 0.0))
            QApplication.processEvents() 
            self.loaded_models[model_name] = MODEL_LOADERS[model_name]()

        model = self.loaded_models[model_name]

        if self.thread and self.thread.isRunning():
            self.thread.terminate()
            self.thread.wait()

        self.thread = DetectionThread(model_func, input_type, model, input_path)
        self.thread.update_frame.connect(self.cam_widget.update_image)
        self.thread.update_info.connect(self.info_panel.set_info)
        self.thread.start()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())