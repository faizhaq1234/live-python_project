"""
realtime_appearance.py
Real-time gender (optional), hair color, and skin tone detection using MediaPipe + OpenCV.

Requirements:
    pip install opencv-python mediapipe numpy scikit-learn

Optional (for gender classification):
    download deploy_gender.prototxt and gender_net.caffemodel
    (place them in same folder and set GENDER_MODEL = True)

Usage:
    python realtime_appearance.py
"""