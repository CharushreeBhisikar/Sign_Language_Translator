import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import tensorflow as tf
import pyttsx3
import threading
import queue
from collections import deque
import time

# === Load models ===
letter_word_model = load_model('model/isl_model.h5')
gesture_model = tf.keras.models.load_model("custom_sign_model.h5")

# === Load labels ===
with open('labels.txt', 'r') as f:
    labels = f.read().splitlines()

gesture_labels = ['Crossed fingers', 'Finger Guns', 'Finger Snap', 'Okay', 'Salute', 'Thumbs Down', 'Thumbs Up', 'Waving']
gesture_responses = {
    'Crossed fingers': "Wishing you the best of luck!",
    'Finger Guns': "Gotcha! Looking sharp!",
    'Finger Snap': "Nice move! That was snappy.",
    'Okay': "Alright! Everything’s good.",
    'Salute': "Respect! Saluting back at you.",
    'Thumbs Down': "Oh no! What went wrong?",
    'Thumbs Up': "Great job! Keep it up!",
    'Waving': "Hey there! Nice to see you!"
}

# === Text-to-speech ===
engine = pyttsx3.init()
speech_queue = queue.Queue()

def speech_worker():
    while True:
        text = speech_queue.get()
        if text is None:
            break
        engine.say(text)
        engine.runAndWait()

threading.Thread(target=speech_worker, daemon=True).start()
def speak(text): speech_queue.put(text)

# === Configuration ===
img_size = 64
confidence_threshold = 0.80
cooldown = 1.5
threshold_frames = 12

# === Variables ===
mode = "letter"
word = ""
sentence = ""
last_letter = ""
last_time = time.time()
prediction_history = deque(maxlen=12)
gesture_timer = 0
gesture_display_text = ""
last_gesture = ""
prev_letter = ""
frames_same = 0

# === Mediapipe Setup ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# === Webcam Capture ===
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

def preprocess_gesture_frame(frame, size):
    try:
        frame = cv2.resize(frame, size)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame = frame / 255.0
        frame = np.expand_dims(frame, axis=-1)
        return np.expand_dims(frame, axis=0)
    except:
        return None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    display_text = f"Mode: {mode.upper()} | Press 'm' to switch"

    if results.multi_hand_landmarks:
        x_min, y_min, x_max, y_max = w, h, 0, 0
        for hand_landmarks in results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                x, y = int(lm.x * w), int(lm.y * h)
                x_min, y_min = min(x_min, x), min(y_min, y)
                x_max, y_max = max(x_max, x), max(y_max, y)
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        offset = 30
        x_min, y_min = max(0, x_min - offset), max(0, y_min - offset)
        x_max, y_max = min(w, x_max + offset), min(h, y_max + offset)
        roi = frame[y_min:y_max, x_min:x_max]

        if roi.size > 0:
            hand_img = cv2.resize(roi, (img_size, img_size))
            normalized = hand_img.astype('float32') / 255.0
            input_tensor = np.expand_dims(normalized, axis=0)

            if mode in ["letter", "word", "sentence"]:
                pred = letter_word_model.predict(input_tensor, verbose=0)[0]
                class_id = np.argmax(pred)
                confidence = pred[class_id]
                label = labels[class_id]

                if confidence > confidence_threshold:
                    if mode == "letter":
                        word = label
                    elif mode == "word":
                        current_time = time.time()
                        if label != last_letter and (current_time - last_time) > cooldown:
                            word += label
                            last_letter = label
                            last_time = current_time
                    elif mode == "sentence":
                        prediction_history.append(class_id)
                        most_common = max(set(prediction_history), key=prediction_history.count)
                        letter = labels[most_common]

                        if letter == prev_letter:
                            frames_same += 1
                        else:
                            frames_same = 0
                            prev_letter = letter

                        if frames_same >= threshold_frames:
                            sentence += letter
                            frames_same = 0
                            prediction_history.clear()

                    cv2.putText(frame, f"{label} ({confidence:.2f})", (x_min, y_min - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            elif mode == "gesture" and gesture_timer == 0:
                input_data = preprocess_gesture_frame(roi, (64, 64))
                if input_data is not None:
                    predictions = gesture_model.predict(input_data, verbose=0)
                    pred_index = np.argmax(predictions[0])
                    confidence = predictions[0][pred_index]
                    label = gesture_labels[pred_index]
                    if confidence > 0.85 and label != last_gesture:
                        last_gesture = label
                        gesture_display_text = gesture_responses.get(label, "Gesture not recognized.")
                        speak(gesture_display_text)
                        gesture_timer = 30
                    cv2.putText(frame, f"{label} ({confidence:.2f})", (x_min, y_min - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            elif gesture_timer > 0:
                gesture_timer -= 1

    # === Display ===
    cv2.putText(frame, display_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    if mode == "gesture":
        if gesture_timer > 0:
            cv2.putText(frame, f"System: {gesture_display_text}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    elif mode == "sentence":
        cv2.putText(frame, f"Sentence: {sentence}", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    else:
        cv2.putText(frame, f"Word: {word}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 180, 255), 2)

    cv2.imshow("Unified ISL Translator", frame)

    # === Key Controls ===
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('m'):
        mode = {
            "letter": "word",
            "word": "sentence",
            "sentence": "gesture",
            "gesture": "letter"
        }[mode]
        word, sentence, prediction_history = "", "", deque(maxlen=12)
        frames_same = 0
    elif mode in ["word", "sentence"]:
        if key == ord('s'):
            speak(word if mode == "word" else sentence)
        elif key == ord('r'):
            if mode == "word":
                word = ""
            else:
                sentence = ""
        elif key == 8:
            if mode == "word":
                word = word[:-1]
            else:
                sentence = sentence[:-1]
        elif mode == "sentence" and key == 32:
            sentence += " "

cap.release()
cv2.destroyAllWindows()
speech_queue.put(None)
