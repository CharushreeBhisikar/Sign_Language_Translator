import os
import cv2
import mediapipe as mp

label = input("Enter sign label (A-Z): ").upper()
save_path = f"data/{label}"
os.makedirs(save_path, exist_ok=True)

cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.7)
img_size = 128  # Increased to capture both hands clearly
count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    if result.multi_hand_landmarks and len(result.multi_hand_landmarks) == 2:
        h, w, _ = frame.shape
        all_x = []
        all_y = []

        for hand_landmarks in result.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                all_x.append(int(lm.x * w))
                all_y.append(int(lm.y * h))

        x_min, y_min = max(min(all_x) - 20, 0), max(min(all_y) - 20, 0)
        x_max, y_max = min(max(all_x) + 20, w), min(max(all_y) + 20, h)

        # Crop both hands together in one image
        hand_img = frame[y_min:y_max, x_min:x_max]
        if hand_img.size == 0:
            continue
        hand_img = cv2.resize(hand_img, (img_size, img_size))

        img_filename = f"{label}_{count}.jpg"
        cv2.imwrite(os.path.join(save_path, img_filename), hand_img)
        count += 1

        # Draw rectangle
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        cv2.putText(frame, f"Saving {img_filename}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Capture Sign with Both Hands", frame)
    if cv2.waitKey(1) & 0xFF == ord('q') or count >= 200:
        break

cap.release()
cv2.destroyAllWindows()
