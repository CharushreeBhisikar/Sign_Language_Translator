import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# === Load model and labels ===
model = load_model('model/isl_model.h5')
with open('labels.txt', 'r') as f:
    labels = f.read().splitlines()

img_size = 64  # Match model input size
confidence_threshold = 0.8

# === MediaPipe Setup ===
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)

# === Start Webcam ===
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        # Get combined bounding box for all hands
        x_min, y_min = w, h
        x_max, y_max = 0, 0

        for hand_landmarks in results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                x, y = int(lm.x * w), int(lm.y * h)
                x_min = min(x_min, x)
                y_min = min(y_min, y)
                x_max = max(x_max, x)
                y_max = max(y_max, y)

        # Add margin
        offset = 30
        x_min = max(0, x_min - offset)
        y_min = max(0, y_min - offset)
        x_max = min(w, x_max + offset)
        y_max = min(h, y_max + offset)

        hand_img = frame[y_min:y_max, x_min:x_max]
        if hand_img.size == 0:
            continue

        # Preprocess
        hand_img = cv2.resize(hand_img, (img_size, img_size))
        hand_img = hand_img.astype('float32') / 255.0
        hand_img = np.expand_dims(hand_img, axis=0)

        # Predict
        pred = model.predict(hand_img)[0]
        class_id = np.argmax(pred)
        confidence = pred[class_id]

        if confidence >= confidence_threshold:
            label = labels[class_id]
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} ({confidence*100:.1f}%)", (x_min, y_min - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Draw landmarks for all hands
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Improved ISL Translator", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
