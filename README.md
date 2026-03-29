Real-Time Sign Language Recognition
🚀 Overview

This project implements a real-time sign language recognition system using hand landmark detection and neural networks.

The system captures live webcam input, extracts hand landmarks using MediaPipe, and predicts sign language gestures using a trained model.

🧠 System Pipeline

Webcam → MediaPipe → Landmark Extraction → Neural Network → Output

🛠️ Tech Stack
Python
OpenCV
MediaPipe
PyTorch
NumPy
📥 Dataset Instructions (IMPORTANT)

The dataset is not included in this repository due to size limitations.

🔽 Download Dataset

Download the ASL dataset from the project folder drive or https://www.kaggle.com/datasets/ayuraj/asl-dataset.

📁 Place Dataset

After downloading and extracting, place the dataset in the following structure:

data/
  raw/
    asl_alphabet/
      ├── A/
      ├── B/
      ├── C/
      ├── ...
      ├── 0/
      ├── 1/

⚠️ Make sure:
Rename the downloaded folder(if from kaggle) to asl_alphabet and then place it correctly.
Each folder contains images of the corresponding gesture
Folder names represent class labels

How to Run
1. Install dependencies
pip install -r requirements.txt
2. Preprocess dataset
python src/preprocess.py
3. Train model
python src/train.py
4. Run real-time system
python src/realtime.py
