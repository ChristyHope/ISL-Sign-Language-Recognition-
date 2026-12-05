import cv2
import numpy as np
import mediapipe as mp
import pickle

WORDS = ['mother', 'father', 'good_morning', 'tomorrow']
FEATURE_SIZE = 338  

# Load the lightweight distance model safely
with open('isl_knn_model.pkl', 'rb') as f:
    model = pickle.load(f)

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def extract_keypoints(results):
    if results.pose_landmarks:
        pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark[:23]]).flatten()
    else:
        pose = np.zeros(23*4)
        
    if results.face_landmarks:
        core_face_indices = [0, 11, 12, 13, 14, 15, 16, 17, 37, 39, 40, 61, 78, 81, 82, 95, 146, 178, 185, 191, 267, 269, 270, 291, 308, 311, 312, 314, 321, 375, 402, 409, 415, 133, 362, 33, 263, 159, 386, 6]
        face_points = [[results.face_landmarks.landmark[idx].x, results.face_landmarks.landmark[idx].y, results.face_landmarks.landmark[idx].z] for idx in core_face_indices]
        face = np.array(face_points).flatten()
    else:
        face = np.zeros(40*3)
        
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, face, lh, rh])

sequence = []
current_display_word = "IDLE (NO SIGN)"
last_predictions = []
stable_word = "IDLE"

cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = holistic.process(image)
        
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-30:] 
        
        hands_visible = (results.left_hand_landmarks is not None) or (results.right_hand_landmarks is not None)
        
        if len(sequence) == 30 and hands_visible:
            live_mean = np.mean(np.array(sequence), axis=0).reshape(1, -1)
            
            # Apply normalization step matching the dataset scaling
            live_normalized = live_mean
            
            predicted_class_idx = model.predict(live_normalized)[0] # Extract raw int value using [0]
            prob = model.predict_proba(live_normalized)[0]          # Extract raw probability row using [0]
            confidence = prob[predicted_class_idx]
            
            # --- RULE 1: MOTHER vs FATHER ---
           rule_word = None
           if results.right_hand_landmarks and results.face_landmarks:
               thumb_y = results.right_hand_landmarks.landmark[4].y
               forehead_y = results.face_landmarks.landmark[10].y
               chin_y = results.face_landmarks.landmark[152].y
           if abs(thumb_y - forehead_y) < 0.08:
               rule_word = "FATHER"
           elif abs(thumb_y - chin_y) < 0.08:
               rule_word = "MOTHER"

# Rule undel rule edukku, illel KNN edukku
effective_word = rule_word if rule_word else WORDS[predicted_class_idx].upper()

if confidence > 0.6 or rule_word:
    last_predictions.append(effective_word)
    last_predictions = last_predictions[-5:]
            if len(last_predictions) == 5 and len(set(last_predictions)) == 1:
               stable_word = last_predictions[0]
            current_display_word = stable_word

        # Interface panel render
        cv2.rectangle(image, (0, 0), (640, 50), (35, 35, 35), -1)
        cv2.putText(image, f"ISL PREDICTION: {current_display_word}", (15, 35), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        
        cv2.imshow('ISL Distance Match Monitor', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
