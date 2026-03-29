import cv2
import mediapipe as mp
import numpy as np
import os
from tqdm import tqdm

# Initialize MediaPipe
mp_hands = mp.solutions.hands


def extract_landmarks(image, hands):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]

        # ----------------------------
        # Normalize landmarks
        # ----------------------------
        xs = [lm.x for lm in hand.landmark]
        ys = [lm.y for lm in hand.landmark]

        min_x, min_y = min(xs), min(ys)

        landmarks = []
        for x, y in zip(xs, ys):
            landmarks.extend([x - min_x, y - min_y])

        return np.array(landmarks)

    return None


def process_dataset(input_dir, output_file):
    data = []
    labels = []

    with mp_hands.Hands(static_image_mode=True, max_num_hands=1) as hands:
        for label in sorted(os.listdir(input_dir)):
            label_path = os.path.join(input_dir, label)

            # Skip non-folders
            if not os.path.isdir(label_path):
                continue

            print(f"\nProcessing class: {label}")

            for img_name in tqdm(os.listdir(label_path)):
                img_path = os.path.join(label_path, img_name)

                img = cv2.imread(img_path)
                if img is None:
                    continue

                landmarks = extract_landmarks(img, hands)

                if landmarks is not None:
                    data.append(landmarks)
                    labels.append(label)

    # Convert to numpy arrays
    X = np.array(data)
    y = np.array(labels)

    print("\nTotal samples:", len(X))

    # Create processed folder if not exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    np.savez(output_file, X=X, y=y)

    print(f"\nSaved dataset to: {output_file}")


if __name__ == "__main__":
    process_dataset(
        input_dir="data/raw/asl_alphabet",
        output_file="data/processed/data.npz"
    )