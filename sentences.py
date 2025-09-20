import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import pyttsx3
import threading
import queue
from collections import deque

# Load model and labels
model = load_model('model/isl_model.h5')
with open('labels.txt', 'r') as f:
    labels = f.read().splitlines()

# Text-to-speech setup with background queue
engine = pyttsx3.init()
speech_queue = queue.Queue()

def speech_worker():
    while True:
        text = speech_queue.get()
        if text is None:
            break
        engine.say(text)
        engine.runAndWait()

speech_thread = threading.Thread(target=speech_worker, daemon=True)
speech_thread.start()

def speak_async(text):
    speech_queue.put(text)

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Settings
img_size = 64
current_word = ""
sentence = ""
prev_letter = ""
frames_same = 0
threshold_frames = 12
confidence_threshold = 0.85
prediction_history = deque(maxlen=12)

# Video capture
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        x_coords, y_coords = [], []
        for hand_landmarks in result.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                x_coords.append(int(lm.x * w))
                y_coords.append(int(lm.y * h))
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        x_min, x_max = max(min(x_coords) - 20, 0), min(max(x_coords) + 20, w)
        y_min, y_max = max(min(y_coords) - 20, 0), min(max(y_coords) + 20, h)

        hand_img = frame[y_min:y_max, x_min:x_max]
        if hand_img.size > 0:
            try:
                resized = cv2.resize(hand_img, (img_size, img_size))
                normalized = resized / 255.0
                reshaped = np.expand_dims(normalized, axis=0)

                prediction = model.predict(reshaped, verbose=0)
                class_id = np.argmax(prediction)
                confidence = prediction[0][class_id]

                if confidence > confidence_threshold:
                    prediction_history.append(class_id)
                    most_common_id = max(set(prediction_history), key=prediction_history.count)
                    letter = labels[most_common_id]

                    if letter == prev_letter:
                        frames_same += 1
                    else:
                        frames_same = 0
                        prev_letter = letter

                    if frames_same >= threshold_frames:
                        current_word += letter
                        frames_same = 0
                        prediction_history.clear()

                    cv2.putText(frame, f"{letter} ({confidence:.2f})", (10, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
                else:
                    prediction_history.clear()
                    prev_letter = ""
                    frames_same = 0
                    cv2.putText(frame, "Low confidence", (10, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)

            except Exception as e:
                pass

    # Show word and sentence
    cv2.putText(frame, f"Word: {current_word}", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 2)
    cv2.putText(frame, f"Sentence: {sentence}", (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    cv2.imshow("ISL Translator", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 32:  # Space
        if current_word:
            sentence += current_word + " "
            current_word = ""
    elif key == 8:  # Backspace
        current_word = current_word[:-1]
    elif key == ord('c'):  # Clear
        current_word = ""
        sentence = ""
    elif key == 13:  # Enter
        if sentence:
            speak_async(sentence.strip())
    elif key == ord('q'):  # Quit
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
speech_queue.put(None)  # Stop speech thread
speech_thread.join()
