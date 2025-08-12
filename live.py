import cv2
import mediapipe as mp
import numpy as np
from sklearn.cluster import KMeans
import os

# ---------- CONFIG ----------
GENDER_MODEL = True  # set False if you DON'T have the caffemodel/prototxt
GENDER_PROTO = "deploy_gender.prototxt"
GENDER_MODEL_FILE = "gender_net.caffemodel"
GENDER_LIST = ["Male", "Female"]
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
# ----------------------------

# Load gender DNN if available
gender_net = None
if GENDER_MODEL:
    if os.path.exists(GENDER_PROTO) and os.path.exists(GENDER_MODEL_FILE):
        gender_net = cv2.dnn.readNetFromCaffe(GENDER_PROTO, GENDER_MODEL_FILE)
        print("[INFO] Gender model loaded.")
    else:
        print("[WARN] Gender model files not found. Skipping gender classification.")
        gender_net = None

# MediaPipe face mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

mp_drawing = mp.solutions.drawing_utils


def get_dominant_color(image, k=3):
    """Return dominant color (BGR) using KMeans on a small ROI."""
    # reshape to list of pixels
    img = image.reshape((-1, 3))
    # drop near-transparent / black pixels if any
    img = img[np.sum(img, axis=1) > 10]
    if len(img) == 0:
        return np.array([0, 0, 0], dtype=np.uint8)
    # use KMeans
    k = min(k, len(img))
    kmeans = KMeans(n_clusters=k, random_state=0).fit(img)
    counts = np.bincount(kmeans.labels_)
    dominant = kmeans.cluster_centers_[np.argmax(counts)]
    return dominant.astype(np.uint8)


def bgr_to_color_name(bgr):
    """Map a BGR color to a simple color name using HSV thresholds (coarse)."""
    rgb = np.array([int(bgr[2]), int(bgr[1]), int(bgr[0])], dtype=np.uint8)
    hsv = cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2HSV)[0][0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    # coarse mapping
    if v < 40:
        return "Black/Dark"
    if s < 30 and v > 200:
        return "Blonde/Light"
    if h < 10 or h > 160:
        return "Red"
    if 10 <= h <= 35:
        return "Brown/Orange"
    if 35 < h <= 85:
        return "Blonde/Light Brown"
    if 85 < h <= 150:
        return "Auburn/Greenish"  # uncommon for hair
    return "Unknown"


def skin_tone_name(bgr):
    """Map average BGR to rough skin tone category using lightness (LAB L channel)."""
    rgb = np.array([int(bgr[2]), int(bgr[1]), int(bgr[0])], dtype=np.uint8)
    lab = cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2LAB)[0][0]
    L = lab[0]  # 0..255
    if L > 190:
        return "Very Fair"
    elif L > 150:
        return "Fair"
    elif L > 110:
        return "Medium"
    elif L > 70:
        return "Olive/Tan"
    else:
        return "Dark"


def classify_gender(face_img_bgr):
    """If gender_net loaded, classify gender. Expects BGR image of face."""
    if gender_net is None:
        return "N/A"
    blob = cv2.dnn.blobFromImage(
        face_img_bgr, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False, crop=False
    )
    gender_net.setInput(blob)
    preds = gender_net.forward()
    i = preds[0].argmax()
    return GENDER_LIST[i]


# Open camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("[INFO] Starting camera. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    h, w, _ = frame.shape
    # convert to RGB for mediapipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    label_lines = []
    if results.multi_face_landmarks:
        # using first face
        face_landmarks = results.multi_face_landmarks[0]

        # find bounding box in pixel coords
        xs = [lm.x for lm in face_landmarks.landmark]
        ys = [lm.y for lm in face_landmarks.landmark]
        min_x = int(max(0, min(xs) * w))
        max_x = int(min(w, max(xs) * w))
        min_y = int(max(0, min(ys) * h))
        max_y = int(min(h, max(ys) * h))

        # expand bbox a little for hair sampling
        bw = max_x - min_x
        bh = max_y - min_y
        pad_x = int(0.15 * bw)
        pad_y = int(0.35 * bh)  # add more above for hair
        x1 = max(0, min_x - pad_x)
        y1 = max(0, min_y - pad_y)
        x2 = min(w, max_x + pad_x)
        y2 = min(h, max_y + int(0.05 * bh))  # a little below

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Face crop for gender model (use tightened face bbox)
        fx1 = min_x
        fy1 = min_y
        fx2 = max_x
        fy2 = max_y
        face_crop = frame[fy1:fy2, fx1:fx2].copy()
        if face_crop.size != 0:
            gender_text = classify_gender(face_crop)
        else:
            gender_text = "N/A"

        # Hair ROI: take area above the face bounding box up to pad_y
        hair_y1 = max(0, min_y - int(0.7 * bh))
        hair_y2 = min_y + int(0.05 * bh)
        hair_x1 = max(0, x1)
        hair_x2 = min(w, x2)
        hair_roi = frame[hair_y1:hair_y2, hair_x1:hair_x2].copy()
        hair_color_name = "Unknown"
        if hair_roi.size != 0:
            # reduce size for speed
            small = cv2.resize(hair_roi, (0, 0), fx=0.25, fy=0.25)
            dom = get_dominant_color(small, k=3)
            hair_color_name = bgr_to_color_name(dom)

            # show hair ROI rectangle
            cv2.rectangle(frame, (hair_x1, hair_y1), (hair_x2, hair_y2), (255, 0, 0), 1)

        # Skin sampling: sample two cheek points from face landmarks (approx)
        # Use landmark indices (left cheek ~ 234, right cheek ~ 454), but we'll compute approx positions:
        # We'll pick points horizontally at 30% and 70% across the face bbox and vertically at 60% down the bbox
        sample_x1 = int(fx1 + 0.3 * bw)
        sample_x2 = int(fx1 + 0.7 * bw)
        sample_y = int(fy1 + 0.55 * bh)
        skin_samples = []
        for sx in (sample_x1, sample_x2):
            sy = sample_y
            sx1 = max(0, sx - 5)
            sy1 = max(0, sy - 5)
            sx2 = min(w, sx + 5)
            sy2 = min(h, sy + 5)
            patch = frame[sy1:sy2, sx1:sx2]
            if patch.size != 0:
                mean_color = cv2.mean(patch)[:3]  # BGR
                skin_samples.append(np.array(mean_color, dtype=np.uint8))
                cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (0, 255, 255), 1)
        if skin_samples:
            avg_skin = np.mean(skin_samples, axis=0).astype(np.uint8)
            skin_name = skin_tone_name(avg_skin)
        else:
            skin_name = "Unknown"

        # Put labels on frame
        label_lines.append(f"Gender: {gender_text}")
        label_lines.append(f"Hair: {hair_color_name}")
        label_lines.append(f"Skin: {skin_name}")

    else:
        label_lines.append("No face detected")

    # Draw label box
    for i, ln in enumerate(label_lines):
        y = 30 + i * 25
        cv2.putText(
            frame, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )

    cv2.imshow("Appearance Detector (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
