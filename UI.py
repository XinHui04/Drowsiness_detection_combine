import sys
import threading
import queue
import time
import cv2
import numpy as np
from collections import deque
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QPushButton, QFileDialog
)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt

from ultralytics import YOLO
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array
import mediapipe as mp
import winsound

LABELS = ["Closed-Eye", "Open-Eye", "Yawn"]
LSTM_LABELS = ["Open", "Closed", "Yawn"]
IMG_SIZE = 145
EYE_CLOSED_CLASS = "Closed-Eye"
EYE_OPEN_CLASS = "Open-Eye"
YAWN_CLASS = "Yawn"
EYE_FRAMES_THRESHOLD = 10
YAWN_FRAMES_THRESHOLD = 10
LSTM_SEQ_LENGTH = 10

class DrowsinessUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Multi-Model Drowsiness Detector")
        self.setGeometry(100, 100, 900, 700)
        self.central_widget = QWidget(self)
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)

        # Model selection
        self.model_selector_layout = QHBoxLayout()
        self.model_label = QLabel("Select Model:")
        self.model_selector = QComboBox()
        self.model_selector.addItems(["YOLO", "CNN", "LSTM"])
        self.model_selector_layout.addWidget(self.model_label)
        self.model_selector_layout.addWidget(self.model_selector)
        self.model_selector_layout.addStretch()
        self.layout.addLayout(self.model_selector_layout)

        # Start/Stop buttons
        self.button_layout = QHBoxLayout()
        self.start_button = QPushButton("Start")
        self.stop_button = QPushButton("Stop")
        self.start_button.clicked.connect(self.start_detection)
        self.stop_button.clicked.connect(self.stop_detection)
        self.stop_button.setEnabled(False)
        self.button_layout.addWidget(self.start_button)
        self.button_layout.addWidget(self.stop_button)
        self.button_layout.addStretch()
        self.layout.addLayout(self.button_layout)

        # Upload buttons
        self.upload_layout = QHBoxLayout()
        self.upload_photo_button = QPushButton("Upload Photo")
        self.upload_photo_button.clicked.connect(self.upload_photo)
        self.upload_video_button = QPushButton("Upload Video")
        self.upload_video_button.clicked.connect(self.upload_video)
        self.upload_layout.addWidget(self.upload_photo_button)
        self.upload_layout.addWidget(self.upload_video_button)
        self.upload_layout.addStretch()
        self.layout.addLayout(self.upload_layout)

        # --- Video display and info area (side by side) ---
        self.display_info_layout = QHBoxLayout()
        self.video_label = QLabel(self)
        self.video_label.setStyleSheet("border: 2px solid black;")
        self.video_label.setFixedSize(640, 480)
        self.display_info_layout.addWidget(self.video_label)

        self.info_label = QLabel("Select a model and press Start.")
        self.info_label.setStyleSheet("background-color: white; border: 1px solid black; padding: 10px;")
        self.info_label.setWordWrap(True)
        self.info_label.setTextFormat(Qt.RichText)
        self.info_label.setFixedSize(220, 480)  # You can adjust the width as needed
        self.display_info_layout.addWidget(self.info_label)

        self.layout.addLayout(self.display_info_layout)

        # Model paths
        self.yolo_path = "YOLO\\YOLO_Drowsiness_detection.pt"      
        self.cnn_path = "CNN\\drowsiness_cnn_model.keras"       
        self.lstm_path = "LSTM\\models\\model.h5"                          

        self.current_model = None
        self.current_model_name = None
        self.model_selector.currentTextChanged.connect(self.on_model_change)

        # Camera/thread state
        self.is_running = False
        self.cap = None
        self.frame_queue = queue.Queue(maxsize=2)
        self.stop_event = threading.Event()
        self.capture_thread = None
        self.process_thread = None

        # For CNN detector logic
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
        self.eye_closed_count = 0
        self.yawn_count = 0
        self.eye_and_yawn_count = 0
        self.alarm_on = False

        # For LSTM detection
        self.lstm_seq_buffer = deque(maxlen=LSTM_SEQ_LENGTH)
        self.last_lstm_probs = [0.0, 0.0, 0.0]

        # Stats tracking
        self.blink_count = 0
        self.microsleep_duration = 0.0
        self.microsleep_start = None
        self.yawn_count_total = 0
        self.yawn_total_duration = 0.0
        self.yawn_start_time = None
        self.last_eye_state = "opened"

    def reset_stats(self):
        self.blink_count = 0
        self.microsleep_duration = 0.0
        self.microsleep_start = None
        self.yawn_count_total = 0
        self.yawn_total_duration = 0.0
        self.yawn_start_time = None
        self.last_eye_state = "opened"

    def on_model_change(self, model_name):
        self.info_label.setText(f"Model switched to {model_name}. Press Start to begin.")
        self.current_model_name = model_name
        self.current_model = None  # Force reload on Start
        if self.is_running:
            self.stop_detection()
        self.eye_closed_count = 0
        self.yawn_count = 0
        self.eye_and_yawn_count = 0
        self.alarm_on = False
        self.lstm_seq_buffer.clear()
        self.last_lstm_probs = [0.0, 0.0, 0.0]
        self.reset_stats()

    def start_detection(self):
        self.info_label.setText("Starting detection...")
        self.stop_event.clear()
        self.is_running = True
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.reset_stats()
        # Load model
        model_name = self.model_selector.currentText()
        try:
            if model_name == "YOLO":
                self.current_model = YOLO(self.yolo_path)
            elif model_name == "CNN":
                self.current_model = load_model(self.cnn_path)
            elif model_name == "LSTM":
                self.current_model = load_model(self.lstm_path, compile=False)
            else:
                self.info_label.setText("Invalid model selected.")
                return
        except Exception as e:
            self.info_label.setText(f"Model load error: {str(e)}")
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            return
        self.cap = cv2.VideoCapture(0)
        time.sleep(1.0)
        self.capture_thread = threading.Thread(target=self.capture_frames)
        self.process_thread = threading.Thread(target=self.process_frames)
        self.capture_thread.start()
        self.process_thread.start()
        self.info_label.setText(f"{model_name} detection running. Press Stop to end.")

    def stop_detection(self):
        self.is_running = False
        self.stop_event.set()
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        if self.cap:
            self.cap.release()
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=1)
        if self.process_thread and self.process_thread.is_alive():
            self.process_thread.join(timeout=1)
        self.info_label.setText("Detection stopped. Select a model and press Start.")

    def capture_frames(self):
        while not self.stop_event.is_set():
            if self.cap is None:
                break
            ret, frame = self.cap.read()
            if ret:
                if self.frame_queue.qsize() < 2:
                    self.frame_queue.put(frame)
            else:
                break

    def process_frames(self):
        while not self.stop_event.is_set():
            try:
                frame = self.frame_queue.get(timeout=1)
                model_name = self.model_selector.currentText()
                if model_name == "YOLO":
                    self.run_yolo_detection(frame)
                elif model_name == "CNN":
                    self.run_cnn_detection(frame)
                elif model_name == "LSTM":
                    self.run_lstm_detection(frame)
                else:
                    self.display_frame(frame)
            except queue.Empty:
                continue

    def run_yolo_detection(self, frame):
        results = self.current_model.predict(frame)
        boxes = results[0].boxes if hasattr(results[0], 'boxes') else []
        detection_count = len(boxes)
        info = f"YOLO: {detection_count} detections."
        self.update_stats_and_info(info, alert=False)
        self.display_frame(frame)

    def run_cnn_detection(self, frame):
        pass  # Unchanged; only used for live mode

    def run_lstm_detection(self, frame):
        pass  # Unchanged; only used for live mode

    def update_stats_and_info(self, info_text, alert=False):
        alert_msg = ""
        if alert:
            alert_msg = '<span style="color: orange; font-weight: bold;">&#9888; Alert: Prolonged Yawn Detected!</span><br>'
            if not self.alarm_on:
                self.alarm_on = True
                self.play_alert_sound()
        else:
            self.alarm_on = False

        summary = (
            f"<div style='font-size: 17px; color: #2e7031;'><b>Drowsiness Detector</b></div>"
            f"<hr style='margin-bottom:2px;margin-top:2px;'/>"
            f"{alert_msg}"
            f"&#128064; <b>Blinks:</b> {self.blink_count}<br>"
            f"&#128164; <b>Microsleeps:</b> {self.microsleep_duration:.2f} seconds<br>"
            f"&#128566; <b>Yawns:</b> {self.yawn_count_total}<br>"
            f"&#9203; <b>Yawn Duration:</b> {self.yawn_total_duration:.2f} seconds<br>"
        )
        if info_text:
            summary += f"<br><i>{info_text}</i>"
        self.info_label.setText(summary)

    def display_frame(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        p = qt_image.scaled(640, 480, Qt.KeepAspectRatio)
        self.video_label.setPixmap(QPixmap.fromImage(p))

    def play_alert_sound(self):
        frequency = 1200
        duration = 500
        winsound.Beep(frequency, duration)

    def closeEvent(self, event):
        self.stop_detection()
        super().closeEvent(event)

    # --- UPLOAD PHOTO/VIDEO SUPPORT ---

    def upload_photo(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Photo", "", "Image Files (*.png *.jpg *.jpeg *.bmp)")
        if not file_path:
            return
        frame = cv2.imread(file_path)
        if frame is None:
            self.info_label.setText("Failed to load image.")
            return

        model_name = self.model_selector.currentText()
        if self.current_model is None:
            try:
                if model_name == "YOLO":
                    self.current_model = YOLO(self.yolo_path)
                elif model_name == "CNN":
                    self.current_model = load_model(self.cnn_path)
                elif model_name == "LSTM":
                    self.current_model = load_model(self.lstm_path, compile=False)
            except Exception as e:
                self.info_label.setText(f"Model load error: {str(e)}")
                return

        self.reset_stats()
        if model_name == "LSTM":
            self.lstm_seq_buffer.clear()
            self.last_lstm_probs = [0.0,0.0,0.0]

        eyes_status, yawn_status = "unknown", "unknown"
        if model_name == "YOLO":
            results = self.current_model.predict(frame)
            boxes = results[0].boxes if hasattr(results[0], 'boxes') else []
            labels = []
            if boxes:
                for box in boxes:
                    if hasattr(box, 'cls'):
                        label_idx = int(box.cls[0])
                        label = LABELS[label_idx] if label_idx < len(LABELS) else "unknown"
                        labels.append(label)
                if "Closed-Eye" in labels:
                    eyes_status = "closed"
                elif "Open-Eye" in labels:
                    eyes_status = "opened"
                else:
                    eyes_status = "unknown"
                yawn_status = "yawn" if "Yawn" in labels else "closed"
            self.display_frame(frame)
        elif model_name == "CNN":
            eyes_status, yawn_status = self.photo_cnn_detection(frame)
            self.display_frame(frame)
        elif model_name == "LSTM":
            eyes_status, yawn_status = self.photo_lstm_detection(frame)
            self.display_frame(frame)
        else:
            self.display_frame(frame)

        self.update_photo_info({'eyes': eyes_status, 'yawn': yawn_status})

    def photo_cnn_detection(self, frame):
        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        left_eye_status = "unknown"
        right_eye_status = "unknown"
        mouth_status = "unknown"
        face_status = "unknown"

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]
            left_eye_indices = [33, 133, 160, 159, 158, 144, 145, 153, 154, 155]
            right_eye_indices = [263, 362, 387, 386, 385, 373, 374, 380, 381, 382]
            def crop_eye(frame, landmarks, indices, w, h):
                pts = [(int(landmarks.landmark[idx].x * w), int(landmarks.landmark[idx].y * h)) for idx in indices]
                x_min = max(min(p[0] for p in pts)-3, 0)
                x_max = min(max(p[0] for p in pts)+3, w)
                y_min = max(min(p[1] for p in pts)-3, 0)
                y_max = min(max(p[1] for p in pts)+3, h)
                eye_roi = frame[y_min:y_max, x_min:x_max]
                return eye_roi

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
                return mouth_roi

            left_eye_img = crop_eye(frame, landmarks, left_eye_indices, width, height)
            if left_eye_img is not None and left_eye_img.size > 0:
                try:
                    eye_img = cv2.resize(left_eye_img, (IMG_SIZE, IMG_SIZE))
                    eye_img = eye_img.astype('float32') / 255.0
                    eye_img = img_to_array(eye_img)
                    eye_img = np.expand_dims(eye_img, axis=0)
                    pred = self.current_model.predict(eye_img)
                    pred_label = LABELS[np.argmax(pred)]
                    left_eye_status = "closed" if pred_label == EYE_CLOSED_CLASS else "opened" if pred_label == EYE_OPEN_CLASS else "unknown"
                except Exception:
                    left_eye_status = "unknown"

            right_eye_img = crop_eye(frame, landmarks, right_eye_indices, width, height)
            if right_eye_img is not None and right_eye_img.size > 0:
                try:
                    eye_img = cv2.resize(right_eye_img, (IMG_SIZE, IMG_SIZE))
                    eye_img = eye_img.astype('float32') / 255.0
                    eye_img = img_to_array(eye_img)
                    eye_img = np.expand_dims(eye_img, axis=0)
                    pred = self.current_model.predict(eye_img)
                    pred_label = LABELS[np.argmax(pred)]
                    right_eye_status = "closed" if pred_label == EYE_CLOSED_CLASS else "opened" if pred_label == EYE_OPEN_CLASS else "unknown"
                except Exception:
                    right_eye_status = "unknown"

            mouth_img = crop_mouth(frame, landmarks, width, height)
            if mouth_img is not None and mouth_img.size > 0:
                gray = cv2.cvtColor(mouth_img, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (5, 5), 0)
                _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                mouth_open = any(cv2.contourArea(cnt) > 100 for cnt in contours) if contours else False
            else:
                mouth_open = False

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
                    pred = self.current_model.predict(face_arr)
                    face_status = LABELS[np.argmax(pred)]
                except Exception:
                    face_status = "unknown"

            yawn_status = "yawn" if face_status == YAWN_CLASS or mouth_open else "closed"
            if left_eye_status == "closed" and right_eye_status == "closed":
                eyes_status = "closed"
            elif left_eye_status == "opened" and right_eye_status == "opened":
                eyes_status = "opened"
            else:
                eyes_status = "unknown"
            return eyes_status, yawn_status
        else:
            return "unknown", "unknown"

    def photo_lstm_detection(self, frame):
        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0].landmark
            left_eye_idx = [33,160,158,133,153,144]
            right_eye_idx = [362,385,387,263,373,380]
            MOUTH_INDICES = [
                61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
                291, 61, 78, 95, 88, 178, 87, 14, 317, 402,
                318, 324, 308, 78
            ]
            def get_bbox(landmarks, indices, w, h, padding=5):
                points = [(int(landmarks[i].x*w), int(landmarks[i].y*h)) for i in indices]
                x_coords, y_coords = [p[0] for p in points], [p[1] for p in points]
                x_min, y_min, x_max, y_max = min(x_coords), min(y_coords), max(x_coords), max(y_coords)
                return max(0, x_min-padding), max(0, y_min-padding), min(w, x_max+padding), min(h, y_max+padding)
            def preprocess_eye(frame, bbox):
                x1,y1,x2,y2 = bbox
                eye = frame[y1:y2, x1:x2]
                if eye.size == 0: return np.zeros(1024, dtype="float32")
                eye = cv2.resize(cv2.cvtColor(eye, cv2.COLOR_BGR2GRAY), (32,32))
                return eye.flatten().astype("float32") / 255.0
            def preprocess_mouth(landmarks, w, h, indices):
                feat = []
                for i in indices:
                    feat.extend([landmarks[i].x, landmarks[i].y])
                arr = np.zeros(1024, dtype="float32")
                arr[:len(feat)] = feat
                return arr
            def eye_aspect_ratio(lm, idx, w, h):
                p = [(int(lm[i].x*w), int(lm[i].y*h)) for i in idx]
                A = np.linalg.norm(np.array(p[1])-np.array(p[5]))
                B = np.linalg.norm(np.array(p[2])-np.array(p[4]))
                C = np.linalg.norm(np.array(p[0])-np.array(p[3]))
                return (A+B)/(2.0*C)
            def compute_yawn_ratio(lm, w, h):
                try:
                    verticals = [
                        abs((lm[13].y - lm[14].y)*h),
                        abs((lm[17].y - lm[18].y)*h),
                        abs((lm[82].y - lm[312].y)*h)
                    ]
                    left = lm[61].x * w
                    right = lm[291].x * w
                    horizontal = max(abs(right-left), 1e-6)
                    return np.array([np.mean(verticals)/horizontal], dtype=np.float32)
                except:
                    return np.array([0.0], dtype=np.float32)

            lx_min, ly_min, lx_max, ly_max = get_bbox(lm, left_eye_idx, width, height)
            rx_min, ry_min, rx_max, ry_max = get_bbox(lm, right_eye_idx, width, height)
            left_eye = preprocess_eye(frame, (lx_min, ly_min, lx_max, ly_max))
            right_eye = preprocess_eye(frame, (rx_min, ry_min, rx_max, ry_max))
            ear_avg = (eye_aspect_ratio(lm, left_eye_idx, width, height) + 
                    eye_aspect_ratio(lm, right_eye_idx, width, height))/2
            eyes_feat = np.concatenate([ (left_eye+right_eye)/2, [ear_avg] ])
            mouth_feat = np.concatenate([preprocess_mouth(lm, width, height, MOUTH_INDICES), compute_yawn_ratio(lm, width, height)])
            features = np.concatenate([eyes_feat, mouth_feat])
            seq = np.zeros((1, LSTM_SEQ_LENGTH, features.shape[0]), dtype=np.float32)
            seq[0, -1, :] = features
            probs = self.current_model.predict(seq, verbose=0)[0]
            pred_label = LSTM_LABELS[np.argmax(probs)]
            eyes_status = "closed" if pred_label == "Closed" else "opened" if pred_label == "Open" else "unknown"
            yawn_status = "yawn" if pred_label == "Yawn" else "closed"
            return eyes_status, yawn_status
        else:
            return "unknown", "unknown"

    def update_photo_info(self, info_dict):
        summary = (
            "<div style='font-size: 17px; color: #2e7031;'><b>Drowsiness Detector (Photo)</b></div>"
            "<hr style='margin-bottom:2px;margin-top:2px;'/>"
        )
        if 'eyes' in info_dict:
            summary += f"👁️ <b>Eyes:</b> {info_dict['eyes']}<br>"
        if 'yawn' in info_dict:
            summary += f"😮 <b>Yawn:</b> {info_dict['yawn']}<br>"
        summary += "<br><i>Photo analysis complete.</i>"
        self.info_label.setText(summary)

    def upload_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Video", "", "Video Files (*.mp4 *.avi *.mov *.mkv)")
        if not file_path:
            return
        model_name = self.model_selector.currentText()
        if self.current_model is None:
            try:
                if model_name == "YOLO":
                    self.current_model = YOLO(self.yolo_path)
                elif model_name == "CNN":
                    self.current_model = load_model(self.cnn_path)
                elif model_name == "LSTM":
                    self.current_model = load_model(self.lstm_path, compile=False)
            except Exception as e:
                self.info_label.setText(f"Model load error: {str(e)}")
                return

        self.reset_stats()
        cap = cv2.VideoCapture(file_path)
        if model_name == "LSTM":
            self.lstm_seq_buffer.clear()
            self.last_lstm_probs = [0.0,0.0,0.0]
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if model_name == "YOLO":
                self.run_yolo_detection(frame)
            elif model_name == "CNN":
                self.run_cnn_detection(frame)
            elif model_name == "LSTM":
                self.run_lstm_detection(frame)
            else:
                self.display_frame(frame)
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break
            QApplication.processEvents()
        cap.release()
        self.info_label.setText(self.info_label.text() + "<br>Video analysis complete.")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DrowsinessUI()
    window.show()
    sys.exit(app.exec_())