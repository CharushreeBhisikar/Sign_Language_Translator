import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import time
import pyttsx3

# Load model and labels
model = load_model('model/isl_model.h5')
with open('labels.txt', 'r') as f:
    labels = f.read().splitlines()

img_size = 64
confidence_threshold = 0.7
cooldown = 2  # seconds between letters

# Mediapipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)

# TTS engine
engine = pyttsx3.init()

# Webcam
cap = cv2.VideoCapture(0)

# Word tracking
word = ""
last_letter = ""
last_time = time.time()

# Prediction buffer for stability
pred_buffer = []
buffer_size = 10

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    display_message = "Please show a sign"

    if results.multi_hand_landmarks:
        # Get bounding box around both hands
        x_min, y_min = w, h
        x_max, y_max = 0, 0

        for hand_landmarks in results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                x, y = int(lm.x * w), int(lm.y * h)
                x_min = min(x_min, x)
                y_min = min(y_min, y)
                x_max = max(x_max, x)
                y_max = max(y_max, y)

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

        # Prediction
        pred = model.predict(hand_img, verbose=0)[0]
        class_id = np.argmax(pred)
        confidence = pred[class_id]

        if confidence >= confidence_threshold:
            label = labels[class_id]
            pred_buffer.append(label)

            if len(pred_buffer) > buffer_size:
                pred_buffer.pop(0)

            # If stable prediction
            if pred_buffer.count(label) >= int(buffer_size * 0.8):
                current_time = time.time()
                if label != last_letter and (current_time - last_time) > cooldown:
                    word += label
                    last_letter = label
                    last_time = current_time
                    pred_buffer = []  # reset buffer after confirmed

            display_message = f"{label} ({confidence*100:.1f}%)"
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        else:
            display_message = "Low confidence - try again"
            pred_buffer = []

        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Show word and status
    cv2.putText(frame, f"Word: {word}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 100, 0), 2)
    cv2.putText(frame, display_message, (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    cv2.imshow("ISL Word Translator", frame)

    # Keyboard controls
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):  # Clear last letter
        word = word[:-1]
    elif key == ord('r'):  # Reset full word
        word = ""
    elif key == ord('s'):  # Speak word
        if word:
            engine.say(word)
            engine.runAndWait()

cap.release()
cv2.destroyAllWindows()