import cv2
import torch
import mediapipe as mp
import numpy as np
from collections import deque

from model import SignModel

# ----------------------------
# Load labels
# ----------------------------
data = np.load("data/processed/data.npz", allow_pickle=True)
original_labels = data["y"]

unique_labels = sorted(list(set(original_labels)))
label_map = {i: label for i, label in enumerate(unique_labels)}

# ----------------------------
# Load model
# ----------------------------
model = SignModel(num_classes=len(label_map))
model.load_state_dict(torch.load("models/best_model.pth"))
model.eval()

# ----------------------------
# MediaPipe setup
# ----------------------------
mp_hands = mp.solutions.hands

# ----------------------------
# Prediction smoothing buffer
# ----------------------------
pred_buffer = deque(maxlen=10)

# ----------------------------
# Webcam
# ----------------------------
cap = cv2.VideoCapture(0)

with mp_hands.Hands() as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        label = ""

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]

            # ----------------------------
            # Extract & normalize landmarks
            # ----------------------------
            xs = [lm.x for lm in hand.landmark]
            ys = [lm.y for lm in hand.landmark]

            min_x, min_y = min(xs), min(ys)

            landmarks = []
            for x, y in zip(xs, ys):
                landmarks.extend([x - min_x, y - min_y])

            if len(landmarks) == 42:
                X = torch.tensor(landmarks, dtype=torch.float32).unsqueeze(0)

                with torch.no_grad():
                    output = model(X)
                    pred = torch.argmax(output).item()

                # ----------------------------
                # Smooth predictions
                # ----------------------------
                pred_buffer.append(pred)

                if len(pred_buffer) == pred_buffer.maxlen:
                    pred = max(set(pred_buffer), key=pred_buffer.count)

                label = label_map[pred]

        # ----------------------------
        # Display UI
        # ----------------------------
        cv2.rectangle(frame, (30, 20), (250, 100), (0, 0, 0), -1)

        cv2.putText(frame, str(label), (50, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 2,
                    (0, 255, 0), 3)

        cv2.imshow("Sign Recognition", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()