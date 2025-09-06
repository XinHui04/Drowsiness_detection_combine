import os
import json
import numpy as np
import cv2
import mediapipe as mp
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils import class_weight

# Config
# DATA_DIR = "/Users/kaiying/Desktop/drowsy2/Drowsiness-Detection-2/"
DATA_DIR = "/Users/Jia Shin/Downloads/drowsy2 2/drowsy2/Drowsiness-Detection-2/"

CLASSES = ["Closed-Eye", "Open-Eye", "Yawn"]

LEFT_EYE_IDX  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
MOUTH_INDICES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 61, 78, 95, 88, 178, 87, 14, 317, 402,
    318, 324, 308, 78
]

SEQUENCE_LENGTH = 10
ALLOW_PARTIAL_MISSING = True
EAR_THRESHOLD = 0.28
YAWN_THRESHOLD = 0.35

# Load COCO JSON
filename_to_label = {}
used_categories = set()
coco_ref = None

for folder in ["train", "valid", "test"]:
    json_file = os.path.join(DATA_DIR, folder, "_annotations.coco.json")
    if not os.path.exists(json_file):
        continue
    with open(json_file) as f:
        coco = json.load(f)
        coco_ref = coco

    for ann in coco["annotations"]:
        used_categories.add(ann["category_id"])

    image_id_to_filename = {img['id']: img['file_name'] for img in coco['images']}
    for ann in coco['annotations']:
        image_id = ann['image_id']
        category_id = ann['category_id']
        filename = image_id_to_filename[image_id]
        label_name = next(c['name'] for c in coco['categories'] if c['id'] == category_id)
        filename_to_label[os.path.join(folder, filename)] = label_name

CLASSES = ["Closed-Eye", "Open-Eye", "Yawn"]
print("Detected CLASSES:", CLASSES)

def eye_aspect_ratio(lm, eye_indices, w, h):
    p = [(int(lm[i].x*w), int(lm[i].y*h)) for i in eye_indices]
    A = np.linalg.norm(np.array(p[1]) - np.array(p[5]))
    B = np.linalg.norm(np.array(p[2]) - np.array(p[4]))
    C = np.linalg.norm(np.array(p[0]) - np.array(p[3]))
    return (A + B) / (2.0 * C)

def preprocess_eye(img, bbox=None):
    h, w = img.shape[:2]
    if bbox:
        x1, y1, x2, y2 = bbox
        eye_img = img[y1:y2, x1:x2]
        if eye_img.size == 0:
            eye_img = cv2.resize(img, (32,32))
        else:
            eye_img = cv2.resize(cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY), (32,32))
    else:
        eye_img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32,32))
    return eye_img.flatten().astype(np.float32)/255.0

def preprocess_mouth_landmarks(lm, w, h):
    coords = []
    for idx in MOUTH_INDICES:
        try:
            x = int(lm[idx].x*w)
            y = int(lm[idx].y*h)
            coords.append([x,y])
        except IndexError:
            continue
    if not coords:
        return np.zeros(1024, dtype=np.float32)
    coords = np.array(coords, dtype=np.float32)
    center = np.mean(coords, axis=0)
    coords -= center
    coords /= (np.std(coords, axis=0)+1e-6)
    feat = coords.flatten()
    if feat.shape[0]<1024:
        feat = np.pad(feat, (0,1024 - feat.shape[0]))
    else:
        feat = feat[:1024]
    return feat.astype(np.float32)

def compute_yawn_ratio(lm, w, h):
    try:
        top = (lm[13].y + lm[14].y)/2*h
        bottom = (lm[17].y + lm[18].y)/2*h
        left = lm[61].x*w
        right = lm[291].x*w
        return np.array([abs(bottom-top)/ (abs(right-left)+1e-6)], dtype=np.float32)
    except:
        return np.array([0.0], dtype=np.float32)

def extract_features(img):
    """
    Returns features, ear_values, yawn_val, mouth_found
    """
    h, w = img.shape[:2]
    features = np.zeros(2050, dtype=np.float32)
    ear_values = [0.0, 0.0]
    yawn_val = np.array([0.0], dtype=np.float32)
    mouth_found = False

    results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0].landmark
        # EAR
        try:
            ear_values = [
                eye_aspect_ratio(lm, LEFT_EYE_IDX, w, h),
                eye_aspect_ratio(lm, RIGHT_EYE_IDX, w, h)
            ]
        except:
            ear_values = [0.0,0.0]
        # Eyes
        eyes_feat = np.zeros(1024, dtype=np.float32)
        # Mouth
        mouth_feat = preprocess_mouth_landmarks(lm, w, h)
        # Yawn ratio
        yawn_val = compute_yawn_ratio(lm, w, h)
        mouth_found = True
    else:
        # Face not detected, fallback to eyes-only crop
        eyes_feat = preprocess_eye(img)
        mouth_feat = np.zeros(1024, dtype=np.float32)
        ear_values = [0.0,0.0]
        yawn_val = np.array([0.0], dtype=np.float32)
        mouth_found = False

    # Combine features
    features = np.concatenate([eyes_feat, np.array([np.mean(ear_values)], dtype=np.float32), mouth_feat, yawn_val])
    return features, ear_values, yawn_val, mouth_found

for path, label in filename_to_label.items():
    if label == "Yawn":
        img = cv2.imread(path)  # load the image
        if img is None:
            print(f"{path}: Skipped, cannot load image")
            continue
        feat, ears, yawn_val, mouth_found = extract_features(img)
        if feat is None:
            print(f"{path}: Skipped, features not extracted")
            continue
        print(f"{path}: yawn_val={yawn_val[0]:.2f}, mouth_found={mouth_found}")

# Mediapipe setup
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(static_image_mode=True)
    
def compute_yawn_ratio_more(lm, img_w, img_h):
    try:
        # inner lips vertical distance
        top = (lm[13].y + lm[14].y)/2 * img_h
        bottom = (lm[17].y + lm[18].y)/2 * img_h
        # horizontal distance between corners
        left = lm[61].x * img_w
        right = lm[291].x * img_w
        vertical = abs(bottom - top)
        horizontal = abs(right - left) + 1e-6
        return np.array([vertical / horizontal], dtype=np.float32)
    except IndexError:
        return np.array([0.0], dtype=np.float32)
    
def extract_mouth_features_fallback(img, landmarks=None):
    h, w = img.shape[:2]
    if landmarks:
        try:
            left = int(landmarks[61].x * w)
            right = int(landmarks[291].x * w)
            top = int(landmarks[13].y * h)
            bottom = int(landmarks[14].y * h)
        except IndexError:
            left, right, top, bottom = w//3, 2*w//3, h//2, 3*h//4
    else:
        # rough center crop for mouth if landmarks missing
        left, right, top, bottom = w//3, 2*w//3, h//2, 3*h//4

    mouth_img = img[top:bottom, left:right]
    if mouth_img.size == 0:
        return np.zeros(1024, dtype=np.float32)
    mouth_gray = cv2.cvtColor(mouth_img, cv2.COLOR_BGR2GRAY)
    mouth_resized = cv2.resize(mouth_gray, (32, 32))
    return mouth_resized.flatten().astype(np.float32) / 255.0

def get_bbox(landmarks, landmark_indices, w, h, padding=5):
    points = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in landmark_indices]
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    x_min, y_min, x_max, y_max = min(x_coords), min(y_coords), max(x_coords), max(y_coords)
    x_min, y_min = max(0, x_min - padding), max(0, y_min - padding)
    x_max, y_max = min(w, x_max + padding), min(h, y_max + padding)
    return x_min, y_min, x_max, y_max

def extract_all_landmarks(image_path, label_name):
    """
    Extract features for one image:
    - Eyes (flattened gray crop)
    - EAR (average)
    - Mouth (crop bounding box around mouth based on landmarks)
    - Yawn ratio
    """
    img = cv2.imread(image_path)
    if img is None:
        return None
    h, w = img.shape[:2]

    #Eye features
    if label_name in ["Closed-Eye", "Open-Eye"]:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        eye_resized = cv2.resize(img_gray, (32, 32))  
        eyes_feat = eye_resized.flatten().astype(np.float32) / 255.0
        ear_val = np.array([0.0], dtype=np.float32)         
        mouth_feat = np.zeros(1024, dtype=np.float32)       # no mouth info
        yawn_val = np.array([0.0], dtype=np.float32)
        return np.concatenate([eyes_feat, ear_val, mouth_feat, yawn_val])
    
    #Yawn/Mouth
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(img_rgb)

    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0].landmark

        # Mouth bounding box
        mx_min, my_min, mx_max, my_max = get_bbox(lm, MOUTH_INDICES, w, h, padding=15)
        mouth_crop = img[my_min:my_max, mx_min:mx_max]
        if mouth_crop.size == 0:
            mouth_feat = np.zeros(1024, dtype=np.float32)
        else:
            mouth_gray = cv2.cvtColor(mouth_crop, cv2.COLOR_BGR2GRAY)
            mouth_resized = cv2.resize(mouth_gray, (32,32))
            mouth_feat = mouth_resized.flatten().astype(np.float32) / 255.0

        # EAR features
        eyes_feat = np.zeros(1024, dtype=np.float32)
        ear_val = np.array([0.0], dtype=np.float32)

        # Yawn ratio
        yawn_val = compute_yawn_ratio_more(lm, w, h)

        return np.concatenate([eyes_feat, ear_val, mouth_feat, yawn_val])
    else:
        # fallback if landmarks missing
        mouth_feat = extract_mouth_features_fallback(img)
        eyes_feat = np.zeros(1024, dtype=np.float32)
        ear_val = np.array([0.0], dtype=np.float32)
        yawn_val = np.array([0.0], dtype=np.float32)
        return np.concatenate([eyes_feat, ear_val, mouth_feat, yawn_val])

# Prepare sequences dataset
X_seq, y_seq = [], []
skipped_sequences = 0
skipped_frames = 0

for folder in ["train", "valid", "test"]:
    folder_path = os.path.join(DATA_DIR, folder)
    files = sorted([f for f in os.listdir(folder_path) if f.endswith((".jpg", ".png"))])
    for i in range(0, len(files) - SEQUENCE_LENGTH + 1):
        seq_landmarks = []
        seq_labels = []
        for j in range(SEQUENCE_LENGTH):
            key = os.path.join(folder, files[i+j])
            if key not in filename_to_label:
                skipped_frames += 1
                seq_landmarks.append(np.zeros(2050, dtype=np.float32))
                seq_labels.append(-1)
                continue

            file_path = os.path.join(folder_path, files[i+j])
            label_name = filename_to_label[key]
            landmarks = extract_all_landmarks(file_path, label_name)

            if landmarks is None or np.all(landmarks == 0):
                skipped_frames += 1
                if ALLOW_PARTIAL_MISSING:
                    landmarks = np.zeros(2050, dtype=np.float32)   # <- fix here
                else:
                    seq_landmarks = []
                    break

            # landmarks = select_features_by_class(landmarks, label_name)
            seq_landmarks.append(landmarks)
            seq_labels.append(CLASSES.index(label_name))

        if seq_landmarks and (ALLOW_PARTIAL_MISSING or -1 not in seq_labels):
            X_seq.append(seq_landmarks)
            # Use the most common label in the sequence
            seq_labels_filtered = [lbl for lbl in seq_labels if lbl != -1]
            y_seq.append(max(set(seq_labels_filtered), key=seq_labels_filtered.count))
        else:
            skipped_sequences += 1

print(f"Skipped frames: {skipped_frames}, skipped sequences: {skipped_sequences}")
print(f"Total sequences collected: {len(X_seq)}")

X_seq = np.array(X_seq, dtype=np.float32)
y_seq = to_categorical(np.array(y_seq), num_classes=len(CLASSES))

# Split dataset
X_train, X_temp, y_train, y_temp = train_test_split(
    X_seq, y_seq, test_size=0.3, random_state=42, stratify=y_seq.argmax(axis=1)
)
X_valid, X_test, y_valid, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Build LSTM model
FEATURES = X_seq.shape[2]

# model = Sequential([
#     LSTM(64, return_sequences=True, input_shape=(SEQUENCE_LENGTH, FEATURES)),
#     Dropout(0.5),
#     LSTM(16),
#     Dense(len(CLASSES), activation="softmax")
# ])

model = Sequential([
    Input(shape=(SEQUENCE_LENGTH, FEATURES)),
    LSTM(64, return_sequences=True),
    Dropout(0.5),
    LSTM(16),
    Dense(len(CLASSES), activation="softmax")
])

model.compile(optimizer=Adam(0.001), loss='categorical_crossentropy', metrics=['accuracy'])

# Train
early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

y_train_labels = np.argmax(y_train, axis=1)
weights = class_weight.compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train_labels),
    y=y_train_labels
)
class_weights = dict(enumerate(weights))
print("Class Weights:", class_weights)

history = model.fit(
    X_train, y_train,
    validation_data=(X_valid, y_valid),
    epochs=20,
    batch_size=16,
    callbacks=[early_stop],
    class_weight=class_weights
)

# Evaluate
loss, acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {acc*100:.2f}% ({acc:.4f})")
print("Train samples:", len(X_train))
print("Valid samples:", len(X_valid))
print("Test samples:", len(X_test))

# Save model
# model.save("models/model.h5")
model.save("models/model.keras")
print("Model saved as model.keras")

# Load model
# model = load_model("models/model.h5")
model = load_model("models/model.keras")
print("Model loaded!")

# Evaluate model
loss, acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {acc*100:.2f}%")

# Predictions & confusion matrix
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred_classes))

print("Classification Report:")
print(classification_report(y_true, y_pred_classes, target_names=CLASSES))

# Predict, can be remove
def predict_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Cannot read {image_path}")
        return

    features, ear_values, yawn_val, mouth_found = extract_features(img)
    X_seq_img = np.array([features]*SEQUENCE_LENGTH, dtype=np.float32).reshape(1, SEQUENCE_LENGTH, -1)
    pred = model.predict(X_seq_img)
    pred_idx = np.argmax(pred)
    if not mouth_found:
        yawn_val_use = 0.0  # can't detect mouth
    else:
        yawn_val_use = yawn_val[0]
    valid_eyes = [ear for ear in ear_values if ear > 0]
    if valid_eyes:
        ear_avg = np.mean(valid_eyes)
    else:
        ear_avg = 1.0 
    if ear_avg < EAR_THRESHOLD and yawn_val_use > YAWN_THRESHOLD:
        drowsy_status = "Drowsy (eyes+mouth)"
    elif (ear_avg < EAR_THRESHOLD and valid_eyes) or (yawn_val_use > YAWN_THRESHOLD and mouth_found):
        drowsy_status = "Drowsy (either)"
    else:
        drowsy_status = "Alert"

    ear_text = f"Left: {ear_values[0]:.2f}, Right: {ear_values[1]:.2f}" if ear_values else "N/A"
    print(f"Prediction: {drowsy_status}")
    print(f"EAR: {ear_text}")
    print(f"Yawn ratio: {yawn_val[0]:.2f}")
    print(f"Mouth detected: {mouth_found}")
    print(f"Probabilities: {pred[0]}")

    display_img = img.copy()
    cv2.putText(display_img, f"Prediction: {drowsy_status}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0),2)
    cv2.putText(display_img, f"EAR: {ear_text}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0),2)
    cv2.putText(display_img, f"Yawn ratio: {yawn_val[0]:.2f}", (10,90), cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
    cv2.putText(display_img, f"Mouth detected: {mouth_found}", (10,120), cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,0,255),2)

    cv2.imshow("Prediction", display_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# TEST_FOLDER = "/Users/kaiying/Desktop/drowsy2/Drowsiness-Detection-2/test"
TEST_FOLDER = "C:/Users/Jia Shin/Downloads/drowsy2 2/drowsy2/Drowsiness-Detection-2/test"
for filename in os.listdir(TEST_FOLDER):
    if filename.lower().endswith((".png", ".jpg", ".jpeg")):
        image_path = os.path.join(TEST_FOLDER, filename)
        predict_image(image_path)

face_mesh.close()