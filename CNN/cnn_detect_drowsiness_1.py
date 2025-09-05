import cv2
import numpy as np
from keras.models import load_model
from keras.preprocessing.image import img_to_array
from playsound import playsound
from threading import Thread
import mediapipe as mp

LABELS = ["Closed-Eye", "Open-Eye", "Yawn"]
IMG_SIZE = 145
ALARM_SOUND = "data/alarm.mp3"
EYE_CLOSED_CLASS = "Closed-Eye"
EYE_OPEN_CLASS = "Open-Eye"
YAWN_CLASS = "Yawn"
EYE_FRAMES_THRESHOLD = 10
YAWN_FRAMES_THRESHOLD = 10

model = load_model("drowsiness_cnn_model.keras")
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)

def start_alarm(sound):
    playsound(sound)

def crop_mouth(frame, landmarks, w, h):
    # Use MediaPipe indices for outer lips (61-78 plus 291-308)
    mouth_indices = list(range(61, 79)) + list(range(291, 309))
    mouth_points = [(int(landmarks.landmark[idx].x * w), int(landmarks.landmark[idx].y * h)) for idx in mouth_indices]
    x_min = min(p[0] for p in mouth_points)
    x_max = max(p[0] for p in mouth_points)
    y_min = min(p[1] for p in mouth_points)
    y_max = max(p[1] for p in mouth_points)
    # Add small margins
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
        return area > 100  # Tune this threshold for mouth crop size!
    return False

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
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    left_eye_status = None
    right_eye_status = None
    mouth_status = "unknown"
    face_status = None

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0]
        # ----- EYE Detection -----
        # MediaPipe indices: left eye (33-133), right eye (263-362)
        # We'll use bounding boxes for each eye
        left_eye_indices = [33, 133, 160, 159, 158, 144, 145, 153, 154, 155]
        right_eye_indices = [263, 362, 387, 386, 385, 373, 374, 380, 381, 382]

        def crop_eye(frame, landmarks, indices, w, h):
            pts = [(int(landmarks.landmark[idx].x * w), int(landmarks.landmark[idx].y * h)) for idx in indices]
            x_min = max(min(p[0] for p in pts)-3, 0)
            x_max = min(max(p[0] for p in pts)+3, w)
            y_min = max(min(p[1] for p in pts)-3, 0)
            y_max = min(max(p[1] for p in pts)+3, h)
            eye_roi = frame[y_min:y_max, x_min:x_max]
            return eye_roi, (x_min, y_min, x_max, y_max)

        # Left eye
        left_eye_img, left_eye_box = crop_eye(frame, landmarks, left_eye_indices, width, height)
        if left_eye_img is not None and left_eye_img.size > 0:
            try:
                eye_img = cv2.resize(left_eye_img, (IMG_SIZE, IMG_SIZE))
                eye_img = eye_img.astype('float32') / 255.0
                eye_img = img_to_array(eye_img)
                eye_img = np.expand_dims(eye_img, axis=0)
                pred = model.predict(eye_img)
                pred_label = LABELS[np.argmax(pred)]
                if pred_label == EYE_CLOSED_CLASS:
                    left_eye_status = "closed"
                elif pred_label == EYE_OPEN_CLASS:
                    left_eye_status = "opened"
                else:
                    left_eye_status = "unknown"
                cv2.rectangle(frame, (left_eye_box[0], left_eye_box[1]), (left_eye_box[2], left_eye_box[3]), (0, 255, 0), 2)
            except:
                left_eye_status = "unknown"

        # Right eye
        right_eye_img, right_eye_box = crop_eye(frame, landmarks, right_eye_indices, width, height)
        if right_eye_img is not None and right_eye_img.size > 0:
            try:
                eye_img = cv2.resize(right_eye_img, (IMG_SIZE, IMG_SIZE))
                eye_img = eye_img.astype('float32') / 255.0
                eye_img = img_to_array(eye_img)
                eye_img = np.expand_dims(eye_img, axis=0)
                pred = model.predict(eye_img)
                pred_label = LABELS[np.argmax(pred)]
                if pred_label == EYE_CLOSED_CLASS:
                    right_eye_status = "closed"
                elif pred_label == EYE_OPEN_CLASS:
                    right_eye_status = "opened"
                else:
                    right_eye_status = "unknown"
                cv2.rectangle(frame, (right_eye_box[0], right_eye_box[1]), (right_eye_box[2], right_eye_box[3]), (255, 0, 0), 2)
            except:
                right_eye_status = "unknown"

        # ----- MOUTH Detection -----
        mouth_img, mouth_box = crop_mouth(frame, landmarks, width, height)
        if mouth_img is not None and mouth_img.size > 0:
            mouth_open = is_mouth_open(mouth_img)
            # Draw mouth box
            cv2.rectangle(frame, (mouth_box[0], mouth_box[1]), (mouth_box[2], mouth_box[3]), (0, 0, 255), 2)
        else:
            mouth_open = False

        # Whole face crop for face_status
        # Find bounding box of entire face mesh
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
                pred = model.predict(face_arr)
                face_status = LABELS[np.argmax(pred)]
            except:
                face_status = "unknown"

        # Mouth status
        if face_status == YAWN_CLASS or mouth_open:
            mouth_status = "yawn"
        else:
            mouth_status = "closed"

        # ----- Drowsiness Logic -----
        if left_eye_status == "closed" and right_eye_status == "closed":
            eye_closed_count += 1
        else:
            eye_closed_count = 0

        if face_status == YAWN_CLASS or mouth_open:
            yawn_count += 1
        else:
            yawn_count = 0

        if (left_eye_status == "closed" and right_eye_status == "closed" and (face_status == YAWN_CLASS or mouth_open)):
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
    else:
        cv2.putText(frame, "No Face Detected", (10, 30), cv2.FONT_HERSHEY_COMPLEX, 0.8, (255, 0, 0), 2)
        eye_closed_count = 0
        yawn_count = 0
        eye_and_yawn_count = 0
        alarm_on = False

    cv2.imshow("Drowsiness Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
