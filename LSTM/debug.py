import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import mediapipe as mp

# Load model
model = load_model("models/model.h5")
class_names = ["Open-Eye", "Closed-Eye", "Yawn"]

# Mediapipe face mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)

# Mouth landmarks indices for yawn detection
MOUTH_INDICES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 61, 78, 95, 88, 178, 87, 14, 317, 402,
    318, 324, 308, 78
]

DROWSY_THRESHOLD_EAR = 0.20

# Eye aspect ratio
def eye_aspect_ratio(lm, eye_indices, w, h):
    p = [(int(lm[i].x*w), int(lm[i].y*h)) for i in eye_indices]
    A = np.linalg.norm(np.array(p[1]) - np.array(p[5]))
    B = np.linalg.norm(np.array(p[2]) - np.array(p[4]))
    C = np.linalg.norm(np.array(p[0]) - np.array(p[3]))
    return (A + B) / (2.0 * C)

# Preprocess mouth landmarks
def preprocess_mouth_landmarks(lm, w, h):
    coords = []
    for idx in MOUTH_INDICES:
        try:
            x = int(lm[idx].x * w)
            y = int(lm[idx].y * h)
            coords.append([x, y])
        except IndexError:
            continue

    if not coords:
        return np.zeros(1024, dtype=np.float32)

    coords = np.array(coords, dtype=np.float32)
    center = np.mean(coords, axis=0)
    coords -= center
    coords /= (np.std(coords, axis=0) + 1e-6)
    feat = coords.flatten()
    if feat.shape[0] < 1024:
        feat = np.pad(feat, (0, 1024 - feat.shape[0]))
    else:
        feat = feat[:1024]
    return feat.astype(np.float32)

# Compute yawn ratio
def compute_yawn_ratio(lm, w, h):
    try:
        top = (lm[13].y + lm[14].y)/2 * h
        bottom = (lm[17].y + lm[18].y)/2 * h
        left = lm[61].x * w
        right = lm[291].x * w
        vertical = abs(bottom - top)
        horizontal = abs(right - left) + 1e-6
        return np.array([vertical / horizontal], dtype=np.float32)
    except IndexError:
        return None  # <-- return None if mouth not found

# # Extract features from one image
# def extract_features(image_path):
#     img = cv2.imread(image_path)
#     if img is None:
#         return None, None, None
#     h, w = img.shape[:2]

#     results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
#     if not results.multi_face_landmarks:
#         return None, img, None

#     lm = results.multi_face_landmarks[0].landmark

#     # Eyes
#     left_eye_idx  = [33, 160, 158, 133, 153, 144]
#     right_eye_idx = [362, 385, 387, 263, 373, 380]
#     ear_values = [
#         eye_aspect_ratio(lm, left_eye_idx, w, h),
#         eye_aspect_ratio(lm, right_eye_idx, w, h)
#     ]
#     ear_avg = np.mean(ear_values)
#     ear_feat = np.array([ear_avg], dtype=np.float32)

#     # Mouth
#     mouth_feat = preprocess_mouth_landmarks(lm, w, h)
#     yawn_val = compute_yawn_ratio(lm, w, h)

#     # Combine all features (eyes_feat zeros for now as placeholder)
#     eyes_feat = np.zeros(1024, dtype=np.float32)
#     features = np.concatenate([eyes_feat, ear_feat, mouth_feat, yawn_val])  # (2050,)

#     return features, img, ear_values, yawn_val

def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None, None, None, None, False
    h, w = img.shape[:2]

    results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not results.multi_face_landmarks:
        return None, img, None, None, False  # face not found

    lm = results.multi_face_landmarks[0].landmark

    # Eyes
    left_eye_idx  = [33, 160, 158, 133, 153, 144]
    right_eye_idx = [362, 385, 387, 263, 373, 380]
    try:
        ear_values = [
            eye_aspect_ratio(lm, left_eye_idx, w, h),
            eye_aspect_ratio(lm, right_eye_idx, w, h)
        ]
        ear_avg = np.mean(ear_values)
        ear_feat = np.array([ear_avg], dtype=np.float32)
    except:
        ear_values = [0.0, 0.0]
        ear_feat = np.array([0.0], dtype=np.float32)

    # Mouth
    mouth_feat = preprocess_mouth_landmarks(lm, w, h)
    yawn_val = compute_yawn_ratio(lm, w, h)
    if yawn_val is None:
        yawn_val = np.array([0.0], dtype=np.float32)
        mouth_feat = np.zeros(1024, dtype=np.float32)
        mouth_found = False
    else:
        mouth_found = True

    # Combine all features
    eyes_feat = np.zeros(1024, dtype=np.float32)
    features = np.concatenate([eyes_feat, ear_feat, mouth_feat, yawn_val])

    return features, img, ear_values, yawn_val, mouth_found

# # Predict one image
# def predict_one_image(image_path):
#     feat, img, ears, yawn_val, mouth_found = extract_features(image_path)
#     if feat is None:
#         print("[ERROR] Cannot extract features.")
#         return

#     if not mouth_found:
#         print("Mouth not detected, skipping yawn check")

#     # Prepare sequence of length 10
#     X_seq = np.array([feat]*10).reshape(1, 10, -1)
#     probs = model.predict(X_seq, verbose=0)[0]
#     pred_idx = np.argmax(probs)
#     pred_label = class_names[pred_idx]
#     # Determine drowsy state
#     yawn_detected = probs[2] > 0.5 or yawn_val[0] > 0.40  # stricter threshold
#     if probs[1] > 0.5:  # Closed-Eye
#         drowsy_status = "Drowsy (Closed Eyes)"
#     elif yawn_detected:
#         drowsy_status = "Drowsy (Yawn)"
#     elif np.mean(ears) < DROWSY_THRESHOLD_EAR:
#         drowsy_status = "Maybe-Tired"
#     else:
#         drowsy_status = "Normal"

#     # Show image with EAR and prediction
#     img_display = img.copy()
#     ear_text = ", ".join([f"{v:.2f}" for v in ears])
#     text = (
#         f"{pred_label} ({drowsy_status})\n"
#         f"EAR: {ear_text}\n"
#         f"Yawn ratio: {yawn_val[0]:.2f}\n"
#         f"Probabilities: Open={probs[0]:.2f}, Closed={probs[1]:.2f}, Yawn={probs[2]:.2f}"
#     )
#     y0, dy = 40, 30
#     for j, line in enumerate(text.split("\n")):
#         y = y0 + j*dy
#         cv2.putText(img_display, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

#     cv2.imshow("Prediction", img_display)
#     cv2.waitKey(0)
#     cv2.destroyAllWindows()

#     print(f"Prediction: {pred_label} ({drowsy_status})")
#     print(f"EAR values: {ear_text}")
#     print(f"Yawn ratio: {yawn_val[0]:.2f}")
#     print(f"Probabilities: {probs}")

def predict_one_image(image_path, seq_len=10):
    feat, img, ears, yawn_val, mouth_found = extract_features(image_path)
    if feat is None:
        print("[ERROR] Cannot extract features.")
        return

    if not mouth_found:
        print("Mouth not detected, skipping yawn check")

    # --- Sequence prep ---
    X_seq = np.expand_dims(feat, axis=(0,1))  # shape = (1,1,2050)
    if seq_len > 1:
        X_seq = np.repeat(X_seq, seq_len, axis=1)  # shape = (1, seq_len, 2050)

    probs = model.predict(X_seq, verbose=0)[0]
    pred_idx = np.argmax(probs)
    pred_label = class_names[pred_idx]

    # --- Drowsy detection ---
    drowsy_conditions = []
    if probs[1] > 0.5:  # Closed-Eye
        drowsy_conditions.append("Closed Eyes")
    if (probs[2] > 0.5) or (mouth_found and yawn_val[0] > 0.40):
        drowsy_conditions.append("Yawn")
    if np.mean(ears) < DROWSY_THRESHOLD_EAR:
        drowsy_conditions.append("Maybe-Tired")

    if drowsy_conditions:
        drowsy_status = "Drowsy (" + " + ".join(drowsy_conditions) + ")"
    else:
        drowsy_status = "Normal"

    # --- Display info ---
    img_display = img.copy()
    ear_text = ", ".join([f"{v:.2f}" for v in ears])
    text = (
        f"{pred_label} ({drowsy_status})\n"
        f"EAR: {ear_text}\n"
        f"Yawn ratio: {yawn_val[0]:.2f}\n"
        f"Probabilities: Open={probs[0]:.2f}, Closed={probs[1]:.2f}, Yawn={probs[2]:.2f}"
    )
    y0, dy = 40, 30
    for j, line in enumerate(text.split("\n")):
        y = y0 + j*dy
        cv2.putText(img_display, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    cv2.imshow("Prediction", img_display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print(f"Prediction: {pred_label} ({drowsy_status})")
    print(f"EAR values: {ear_text}")
    print(f"Yawn ratio: {yawn_val[0]:.2f}")
    print(f"Probabilities: {probs}")

if __name__ == "__main__":
    folder = "/Users/kaiying/Desktop/drowsy2/Drowsiness-Detection-2/test"
    for filename in os.listdir(folder):
        if filename.lower().endswith((".png", ".jpg", ".jpeg")):
            image_path = os.path.join(folder, filename)
            print(f"\nProcessing: {filename}")
            predict_one_image(image_path)

# Close face mesh
face_mesh.close()