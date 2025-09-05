import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from collections import deque
import math

SEQUENCE_LENGTH = 10
FPS = 30
# yawn_thresh = 0.4 
SEQ_BUFFER = deque(maxlen=SEQUENCE_LENGTH)

MOUTH_INDICES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 61, 78, 95, 88, 178, 87, 14, 317, 402,
    318, 324, 308, 78
]

MOUTH_LANDMARKS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]

# Inner lips
INNER_LIPS = [13, 14, 17, 18, 82, 312]
# Outer lips
OUTER_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
               291, 61, 78, 95, 88, 178, 87, 14, 317, 402,
               318, 324, 308, 78]

lstm_model = load_model('models/model.h5')

def get_head_pitch_yaw_roll(lm, w, h):
    # 2D approximation
    nose = np.array([lm[1].x*w, lm[1].y*h])
    left_eye = np.array([lm[33].x*w, lm[33].y*h])
    right_eye = np.array([lm[263].x*w, lm[263].y*h])
    # roll: tilt of eyes
    eye_line = right_eye - left_eye
    roll = math.atan2(eye_line[1], eye_line[0]) * 180 / math.pi
    # yaw: nose relative to eyes (left-right)
    yaw = math.atan2(nose[0] - (left_eye[0]+right_eye[0])/2,
                     eye_line[0] if eye_line[0]!=0 else 1e-6) * 180 / math.pi    
    # pitch: vertical movement of nose relative to eyes
    pitch = math.atan2(nose[1] - (left_eye[1]+right_eye[1])/2,
                       eye_line[1] if eye_line[1]!=0 else 1e-6) * 180 / math.pi
    return pitch, yaw, roll

mp_face_mesh = mp.solutions.face_mesh

def get_status_color(status):
    return {"Normal": (0,255,0), "Sleepy": (0,255,255), "Drowsy": (0,0,255)}.get(status, (0,255,0))

def get_bbox(landmarks, indices, w, h, padding=5):
    points = [(int(landmarks[i].x*w), int(landmarks[i].y*h)) for i in indices]
    x_coords, y_coords = [p[0] for p in points], [p[1] for p in points]
    x_min, y_min, x_max, y_max = min(x_coords), min(y_coords), max(x_coords), max(y_coords)
    return max(0, x_min-padding), max(0, y_min-padding), min(w, x_max+padding), min(h, y_max+padding)

# def get_mouth_bbox(lm, w, h, padding_top=5, padding_bottom=5, padding_side=5):
#     all_indices = INNER_LIPS + OUTER_LIPS
#     points = [(int(lm[i].x*w), int(lm[i].y*h)) for i in all_indices]
#     x_coords, y_coords = [p[0] for p in points], [p[1] for p in points]
#     x_min, y_min, x_max, y_max = min(x_coords), min(y_coords), max(x_coords), max(y_coords)
    
#     # Use separate padding
#     x_min = max(0, x_min - padding_side)
#     x_max = min(w, x_max + padding_side)
#     y_min = max(0, y_min - padding_top)
#     y_max = min(h, y_max + padding_bottom)
    
#     return x_min, y_min, x_max, y_max

def get_mouth_bbox(lm, w, h, padding_top=15, padding_bottom=8, padding_side=10):
    all_indices = INNER_LIPS + OUTER_LIPS
    points = [(int(lm[i].x*w), int(lm[i].y*h)) for i in all_indices]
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
    
def safe_imshow(name, frame, bbox):
    x1, y1, x2, y2 = bbox
    if x2 > x1 and y2 > y1:
        cv2.imshow(name, frame[y1:y2, x1:x2])
    else:
        print(f"Skipping imshow {name}: invalid bbox {bbox}")

def extract_features(frame, lm, w, h):
    left_eye_idx = [33,160,158,133,153,144]
    right_eye_idx = [362,385,387,263,373,380]
    lx_min, ly_min, lx_max, ly_max = get_bbox(lm, left_eye_idx, w, h)
    rx_min, ry_min, rx_max, ry_max = get_bbox(lm, right_eye_idx, w, h)
    left_eye = preprocess_eye(frame, (lx_min, ly_min, lx_max, ly_max))
    right_eye = preprocess_eye(frame, (rx_min, ry_min, rx_max, ry_max))
    ear_avg = (eye_aspect_ratio(lm, left_eye_idx, w, h) + eye_aspect_ratio(lm, right_eye_idx, w, h))/2
    # eyes_feat = np.concatenate([ (left_eye+right_eye)/2, [ear_avg] ])
    left_eye = preprocess_eye(frame, (lx_min, ly_min, lx_max, ly_max))
    right_eye = preprocess_eye(frame, (rx_min, ry_min, rx_max, ry_max))
    ear_avg = (eye_aspect_ratio(lm, left_eye_idx, w, h) + eye_aspect_ratio(lm, right_eye_idx, w, h))/2
    safe_imshow("Left Eye", frame, (lx_min, ly_min, lx_max, ly_max))
    safe_imshow("Right Eye", frame, (rx_min, ry_min, rx_max, ry_max))
    print("EAR left, right:", eye_aspect_ratio(lm, left_eye_idx, w, h), eye_aspect_ratio(lm, right_eye_idx, w, h))
    # Use average of left+right eyes as before
    eyes_feat = np.concatenate([ (left_eye+right_eye)/2, [ear_avg] ])
    mouth_feat = np.concatenate([preprocess_mouth(lm, w, h, MOUTH_INDICES), compute_yawn_ratio(lm, w, h)])
    return np.concatenate([eyes_feat, mouth_feat])  # shape (2050,)

# # ========= WINDOW UTILS =========
# cv2.namedWindow("Left Eye", cv2.WINDOW_NORMAL)
# cv2.namedWindow("Right Eye", cv2.WINDOW_NORMAL)
# cv2.namedWindow("Mouth", cv2.WINDOW_NORMAL)

# # Position the windows (you can adjust these values)
# cv2.moveWindow("Left Eye", 700, 50)
# cv2.moveWindow("Right Eye", 700, 250)
# cv2.moveWindow("Mouth", 700, 450)

def safe_imshow_crop(name, frame, bbox):
    x1, y1, x2, y2 = bbox
    if x2 > x1 and y2 > y1:
        crop = frame[y1:y2, x1:x2]
        if crop.size > 0:
            cv2.imshow(name, crop)
            return crop
    return None

def extract_features_debug(frame, lm, w, h):
    left_eye_idx = [33,160,158,133,153,144]
    right_eye_idx = [362,385,387,263,373,380]
    lx_min, ly_min, lx_max, ly_max = get_bbox(lm, left_eye_idx, w, h)
    rx_min, ry_min, rx_max, ry_max = get_bbox(lm, right_eye_idx, w, h)
    left_eye = preprocess_eye(frame, (lx_min, ly_min, lx_max, ly_max))
    right_eye = preprocess_eye(frame, (rx_min, ry_min, rx_max, ry_max))
    ear_avg = (eye_aspect_ratio(lm, left_eye_idx, w, h) + 
               eye_aspect_ratio(lm, right_eye_idx, w, h)) / 2.0
    # safe_imshow_crop("Left Eye", frame, (lx_min, ly_min, lx_max, ly_max))
    # safe_imshow_crop("Right Eye", frame, (rx_min, ry_min, rx_max, ry_max))
    # safe_imshow_crop("Mouth", frame, mouth_bbox)
    eyes_feat = np.concatenate([(left_eye+right_eye)/2, [ear_avg]])
    mouth_feat = np.concatenate([preprocess_mouth(lm, w, h, MOUTH_INDICES), compute_yawn_ratio(lm, w, h)])
    features = np.concatenate([eyes_feat, mouth_feat])
    print("Feature vector min/max/mean:", features.min(), features.max(), features.mean())
    return features

# cap = cv2.VideoCapture(0)
# with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh:

#     frame_count = 0
#     frame_closed = 0
#     consec_yawn = 0
#     prev_status = "Normal"
#     last_probs = [0.0,0.0,0.0]
#     dynamic_thresh = 0.45

#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret: break
#         frame_count += 1
#         frame = cv2.flip(frame,1)
#         h,w = frame.shape[:2]
#         results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

#         if results.multi_face_landmarks:
#             lm = results.multi_face_landmarks[0].landmark

#             # features = extract_features(frame, lm, w, h)
#             features = extract_features_debug(frame, lm, w, h)
#             SEQ_BUFFER.append(features)
#             print("Features min/max/mean:", features.min(), features.max(), features.mean())

#             if len(SEQ_BUFFER) == SEQUENCE_LENGTH:
#                 seq = np.array(SEQ_BUFFER)[None,...]
#                 probs = lstm_model.predict(seq, verbose=0)[0]
#             else:
#                 probs = last_probs
            
#             last_probs = probs
#             prob_open, prob_close, prob_yawn = probs

#             pitch, yaw, roll = get_head_pitch_yaw_roll(lm, w, h)

#             # --- ADJUST EAR threshold dynamically ---
#             EAR = (eye_aspect_ratio(lm, [33,160,158,133,153,144], w, h) +
#                 eye_aspect_ratio(lm, [362,385,387,263,373,380], w, h)) / 2.0
#             yawn_ratio = compute_yawn_ratio(lm, w, h)[0]
            
#             # TEMPORARY REAL-TIME PROXY (bypass LSTM for debugging)
#             EAR_min = 0.10  # typical fully closed
#             EAR_max = 0.30  # typical fully open
#             EAR_partial = 0.22 # partially open
#             prob_open = np.clip((EAR - EAR_min) / (EAR_max - EAR_min), 0, 1)
#             prob_close = 1.0 - prob_open
#             prob_yawn  = yawn_ratio * 1.75    # scale for testing

#             # --- Dynamic threshold adjustment based on head pitch ---
#             adjusted_thresh = dynamic_thresh
#             if pitch > 15:  # looking down
#                 adjusted_thresh *= 1.2
#             elif pitch < -10:  # looking up
#                 adjusted_thresh *= 0.9

#             # # --- Determine eye status with partially open ---
#             EAR_partial = 0.22  # tune this threshold
#             if EAR < EAR_min:
#                 eye_status = "Closed"
#             elif EAR_min <= EAR < EAR_partial:
#                 eye_status = "Partially Open"
#             else:
#                 eye_status = "Open"

#             # Weight LSTM and EAR
#             weight_lstm = 0.7
#             weight_ear = 0.3

#             # Probabilities
#             prob_close = weight_lstm * prob_close + weight_ear * (1.0 if EAR < EAR_min else 0.0)
#             prob_open  = weight_lstm * prob_open  + weight_ear * (1.0 if EAR >= EAR_partial else 0.0)
#             prob_yawn  = weight_lstm * prob_yawn  + weight_ear * compute_yawn_ratio(lm, w, h)[0] * 1.75

#             frame_closed = frame_closed + 1 if prob_close > adjusted_thresh else 0
#             frame_partial = frame_partial + 1 if eye_status == "Partially Open" else 0
#             consec_yawn = consec_yawn + 1 if prob_yawn > yawn_thresh else 0

#             # --- Determine status ---
#             if consec_yawn >= int(0.75 * FPS):  
#                 # yawn lasting ~0.75 sec → Sleepy
#                 status = "Sleepy"
#             elif consec_yawn > 0 and eye_status in ["Partially Open", "Closed"]:
#                 # ongoing yawn with partially open or closed eyes → Sleepy
#                 status = "Sleepy"
#             elif frame_partial >= sleepy_thresh:  
#                 # partially open eyes lasting long → Sleepy
#                 status = "Sleepy"
#             elif frame_closed >= drowsy_thresh:
#                 # eyes closed for long without yawn → Drowsy
#                 status = "Drowsy"
#             else:
#                 # everything else → Normal
#                 status = "Normal"

#             for idx_group, col in zip([[33,160,158,133,153,144],[362,385,387,263,373,380],[0]], # mouth uses 0 as placeholder
#                                     [(0,255,0),(0,255,0),(0,255,0)]):
#                 if idx_group == [0]:  # mouth
#                     x1,y1,x2,y2 = get_mouth_bbox(lm, w, h)
#                 else:
#                     x1,y1,x2,y2 = get_bbox(lm, idx_group, w, h, padding=10)
#                 cv2.rectangle(frame,(x1,y1),(x2,y2),col,2)

#                 # Display status
#             cv2.putText(frame, f"Status: {status}", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, get_status_color(status), 2)
#             cv2.putText(frame,f"Eye: {eye_status}",(10,70),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
#             cv2.putText(frame,f"Open={prob_open:.2f} Close={prob_close:.2f} Yawn={prob_yawn:.2f}",(10,100),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

#             if status != prev_status:
#                 print(f"[Frame {frame_count}] Status change: {prev_status} -> {status}")
#                 prev_status = status
            
#             # After computing pitch, yaw, roll
#             cv2.putText(frame, f"Pitch={pitch:.1f} Yaw={yaw:.1f} Roll={roll:.1f}",
#                         (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

#         else:
#             cv2.putText(frame,"No face detected",(50,50),cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,0,255),2)

#         cv2.imshow("Drowsiness Detection (LSTM)", frame)
#         if cv2.waitKey(1) & 0xFF == ord('q'): break

# cap.release()
# cv2.destroyAllWindows()

def is_real_mouth_open(lm, w, h, min_vgap=12, min_hgap=25):
    # Vertical gap: top lip (13) - bottom lip (14)
    vgap = abs((lm[13].y - lm[14].y) * h)
    # Horizontal gap: left mouth corner (61) - right mouth corner (291)
    hgap = abs((lm[291].x - lm[61].x) * w)
    if vgap > min_vgap and hgap > min_hgap:
        return True
    return False

cap = cv2.VideoCapture(0)
with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                           min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh:

    frame_count = 0
    frame_closed = 0
    frame_partial = 0
    consec_yawn = 0
    prev_status = "Normal"
    last_probs = [0.0, 0.0, 0.0]
    yawn_min = 0.10  # ignore tiny mouth openings
    yawn_max = 0.35
    yawn_thresh = 0.45  # only trigger for real yawns
    dynamic_thresh = 0.4    # for EAR

    EAR_MIN_CLOSED = 0.12
    EAR_PARTIAL   = 0.22
    EAR_MAX_OPEN  = 0.28

    # SLEEPY_SEC = 1.0
    # DROWSY_SEC = 1.0

    sleepy_thresh = int(1.0 * FPS) 
    drowsy_thresh = int(1.0 * FPS)
    # yawn_thresh = 0.5      

    yawn_history = deque(maxlen=5)       

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame_count += 1
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0].landmark
            features = extract_features_debug(frame, lm, w, h)
            SEQ_BUFFER.append(features)

            weight_lstm = 0.4
            weight_ear  = 0.6

            if len(SEQ_BUFFER) == SEQUENCE_LENGTH:
                seq = np.array(SEQ_BUFFER)[None, ...]
                probs = lstm_model.predict(seq, verbose=0)[0]
                print("LSTM probs:", probs)
            else:
                probs = last_probs
            last_probs = probs

            prob_open, prob_close, prob_yawn = probs
            pitch, yaw, roll = get_head_pitch_yaw_roll(lm, w, h)

            # EAR calculation
            left_eye_idx = [33,160,158,133,153,144]
            right_eye_idx = [362,385,387,263,373,380]
            EAR = (eye_aspect_ratio(lm, left_eye_idx, w, h) +
                eye_aspect_ratio(lm, right_eye_idx, w, h)) / 2.0
            print("EAR:", EAR)
            yawn_ratio = compute_yawn_ratio(lm, w, h)[0]

            # Update yawn history buffer
            yawn_history.append(yawn_ratio)
            if len(yawn_history) > FPS:   # keep only ~1 second
                yawn_history.pop(0)

            # Smooth + normalize
            yawn_smoothed = np.mean(yawn_history)
            yawn_ratio_clamped = np.clip(yawn_smoothed, yawn_min, yawn_max)
            yawn_scaled = (yawn_ratio_clamped - yawn_min) / (yawn_max - yawn_min)

            if not is_real_mouth_open(lm, w, h):
                yawn_scaled = 0.0

            # # Apply head pose adjustment (reduce false yawns at extreme pitch/yaw)
            # yawn_adj = 1.0
            # if abs(pitch) > 20 or abs(yaw) > 20:
            #     yawn_adj = 1.2
            # yawn_scaled /= yawn_adj   # adjust AFTER smoothing

            # Final probability mixing
            prob_yawn = weight_lstm * prob_yawn + weight_ear * yawn_scaled

            # --- Dynamic adjustment with head pitch ---
            # If head is tilted down (pitch > 15°), eyes look narrower → lower EAR thresholds
            # If head is tilted up (pitch < -10°), eyes look wider → raise EAR thresholds
            pitch_adj = 0.0
            if pitch > 15:      # looking down
                pitch_adj = -0.02   # make EAR threshold lower
            elif pitch < -10:   # looking up
                pitch_adj = +0.02   # make EAR threshold higher

            EAR_MIN_CLOSED_ADJ = EAR_MIN_CLOSED + pitch_adj
            EAR_PARTIAL_ADJ    = EAR_PARTIAL    + pitch_adj
            EAR_MAX_OPEN_ADJ   = EAR_MAX_OPEN   + pitch_adj

            # Recalculate normalized EAR with adjusted thresholds
            ear_norm = np.clip((EAR - EAR_MIN_CLOSED_ADJ) / (EAR_MAX_OPEN_ADJ - EAR_MIN_CLOSED_ADJ), 0, 1)
            ear_close_prob = 1.0 - ear_norm
            ear_open_prob  = ear_norm

            # # Compute eye probabilities
            # ear_norm = np.clip((EAR - EAR_MIN_CLOSED) / (EAR_MAX_OPEN - EAR_MIN_CLOSED), 0, 1)
            # ear_close_prob = 1.0 - ear_norm
            # ear_open_prob  = ear_norm

            # yawn_history.append(yawn_ratio)
            # yawn_smoothed = np.mean(yawn_history)
            # yawn_ratio_clamped = np.clip(yawn_smoothed, yawn_min, yawn_max)
            # yawn_scaled = (yawn_ratio_clamped - yawn_min)/(yawn_max - yawn_min)
            
            # Combine with LSTM
            prob_close = weight_lstm * prob_close + weight_ear * ear_close_prob
            prob_open  = weight_lstm * prob_open  + weight_ear * ear_open_prob
            # prob_yawn  = weight_lstm * prob_yawn  + weight_ear * yawn_scaled

            # Update eye status
            if EAR < EAR_MIN_CLOSED_ADJ:
                eye_status = "Closed"
            elif EAR < EAR_PARTIAL_ADJ:
                eye_status = "Partially Open"
            else:
                eye_status = "Open"

            # # Update frame counters
            # frame_closed = frame_closed + 1 if prob_close > 0.85 else max(0, frame_closed-1)
            # frame_partial = frame_partial + 1 if eye_status=="Partially Open" else max(0, frame_partial-1)
            # # consec_yawn = consec_yawn + 1 if prob_yawn > yawn_thresh else max(0, consec_yawn-1)

            # # if yawn_scaled > yawn_thresh or eye_status in ["Partially Open", "Closed"]:
            # #     consec_yawn += 1
            # # else:
            # #     consec_yawn = max(0, consec_yawn - 1)

            # if (prob_yawn > yawn_thresh) or (yawn_scaled > yawn_thresh) or (eye_status in ["Partially Open", "Closed"]):
            #     consec_yawn += 1
            # else:
            #     consec_yawn = max(0, consec_yawn - 1)

            # # Determine status
            # if consec_yawn >= int(0.65 * FPS):
            #     status = "Sleepy"
            # # elif consec_yawn > 0 and eye_status in ["Partially Open", "Closed"]:
            # #     status = "Sleepy"
            # elif frame_partial >= sleepy_thresh:
            #     status = "Sleepy"
            # elif frame_closed >= drowsy_thresh:
            #     status = "Drowsy"
            # else:
            #     status = "Normal"
                
            # --- Yawn detection ---
            if (prob_yawn > yawn_thresh) or (yawn_scaled > yawn_thresh):
                consec_yawn += 1
            else:
                consec_yawn = max(0, consec_yawn - 1)

            # --- Eye detection ---
            frame_closed  = frame_closed + 1 if eye_status == "Closed" else max(0, frame_closed - 1)
            frame_partial = frame_partial + 1 if eye_status == "Partially Open" else max(0, frame_partial - 1)

            # --- Status decision ---
            if consec_yawn >= int(0.65 * FPS):   # yawning long enough
                status = "Sleepy"
            elif (frame_partial >= sleepy_thresh) or (consec_yawn > 0 and eye_status in ["Partially Open", "Closed"]):
                # partially open too long, OR yawning while eyes not fully open
                status = "Sleepy"
            elif frame_closed >= drowsy_thresh:  # eyes closed long enough
                status = "Drowsy"
            else:
                status = "Normal"
            
            print(f"EAR={EAR:.3f}, ear_close_prob={ear_close_prob:.2f}, prob_close={prob_close:.2f}, yawn_ratio={yawn_ratio:.3f}, prob_yawn={prob_yawn:.2f}")

            # Draw bounding boxes
            for idx_group, col in zip([[33,160,158,133,153,144], [362,385,387,263,373,380], [0]],
                                      [(0,255,0),(0,255,0),(0,255,0)]):
                if idx_group == [0]:
                    x1,y1,x2,y2 = get_mouth_bbox(lm, w, h)
                else:
                    x1,y1,x2,y2 = get_bbox(lm, idx_group, w, h, padding=10)
                cv2.rectangle(frame,(x1,y1),(x2,y2),col,2)

            # Display info
            cv2.putText(frame, f"Status: {status}", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, get_status_color(status), 2)
            cv2.putText(frame,f"Eye: {eye_status}",(10,70),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
            cv2.putText(frame,f"Open={prob_open:.2f} Close={prob_close:.2f} Yawn={prob_yawn:.2f}",(10,100),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
            cv2.putText(frame, f"Pitch={pitch:.1f} Yaw={yaw:.1f} Roll={roll:.1f}",(10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

            if status != prev_status:
                print(f"[Frame {frame_count}] Status change: {prev_status} -> {status}")
                prev_status = status

        else:
            cv2.putText(frame,"No face detected",(50,50),cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,0,255),2)

        cv2.imshow("Drowsiness Detection (LSTM)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()