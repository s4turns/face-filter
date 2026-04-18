"""
face_filter.py — composite your live eyes + mouth onto any base image

Usage:
    python face_filter.py <base_image>
    python face_filter.py "C:\\Users\\you\\Pictures\\photo.jpg"

Requirements:
    pip install opencv-python mediapipe numpy

In OBS: Add Source → Window Capture → select this window.
"""
import sys
import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

LEFT_EYE  = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]
RIGHT_EYE = [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]
LIPS      = [
    61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146,
    78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95,
]
REGIONS = [LEFT_EYE, RIGHT_EYE, LIPS]

WINDOW = "Face Filter  |  Q = quit"


def ensure_model() -> None:
    if not os.path.exists(MODEL_PATH):
        print("Downloading face landmark model (~29 MB)…")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Done.")


def make_detector() -> mp_vision.FaceLandmarker:
    ensure_model()
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
    )
    return mp_vision.FaceLandmarker.create_from_options(options)


def get_pts(detector: mp_vision.FaceLandmarker, bgr: np.ndarray) -> np.ndarray | None:
    h, w = bgr.shape[:2]
    rgb    = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_img)
    if not result.face_landmarks:
        return None
    lm = result.face_landmarks[0]
    return np.array([[l.x * w, l.y * h] for l in lm], dtype=np.float32)


def face_width(pts: np.ndarray) -> float:
    # Distance between left and right face-oval edges (landmarks 234, 454)
    return float(np.linalg.norm(pts[454] - pts[234]))


def region_mask(pts: np.ndarray, w: int, h: int, pad: int, blur: int, ellipse: bool = False) -> np.ndarray:
    cx = int(round(pts[:, 0].mean()))
    cy = int(round(pts[:, 1].mean()))
    dists = np.linalg.norm(pts - np.array([cx, cy], dtype=np.float32), axis=1)
    r = int(dists.max()) + pad
    mask = np.zeros((h, w), dtype=np.uint8)
    if ellipse:
        rx = int((pts[:, 0].max() - pts[:, 0].min()) / 2) + pad
        ry = int((pts[:, 1].max() - pts[:, 1].min()) / 2) + pad
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    else:
        cv2.circle(mask, (cx, cy), r, 255, -1)
    if blur > 0:
        k    = blur * 2 + 1
        mask = cv2.GaussianBlur(mask, (k, k), blur)
    return mask


def aligned_affine(src_pts: np.ndarray, dst_pts: np.ndarray, target_scale: float) -> np.ndarray | None:
    """Per-region affine with scale locked to the global face scale ratio."""
    M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC)
    if M is None:
        return None
    angle  = np.arctan2(M[1, 0], M[0, 0])
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    s      = target_scale
    ms, md = src_pts.mean(axis=0), dst_pts.mean(axis=0)
    tx     = md[0] - s * (ms[0] * cos_a - ms[1] * sin_a)
    ty     = md[1] - s * (ms[0] * sin_a + ms[1] * cos_a)
    return np.array([[s * cos_a, -s * sin_a, tx],
                     [s * sin_a,  s * cos_a, ty]], dtype=np.float32)


def composite(
    base: np.ndarray,
    webcam: np.ndarray,
    base_pts: np.ndarray,
    cam_pts: np.ndarray,
    pad: int,
    blur: int,
) -> np.ndarray:
    h, w   = base.shape[:2]
    result = base.copy().astype(np.float32)
    scale  = face_width(base_pts) / max(face_width(cam_pts), 1.0)

    for i, region_indices in enumerate(REGIONS):
        bp = base_pts[region_indices]
        cp = cam_pts[region_indices]

        M = aligned_affine(cp, bp, scale)
        if M is None:
            continue

        warped = cv2.warpAffine(webcam, M, (w, h))
        # Eyes → circle, mouth → ellipse
        mask   = region_mask(bp, w, h, pad, blur, ellipse=(i == 2))
        alpha  = mask.astype(np.float32)[:, :, None] / 255.0
        result = result * (1 - alpha) + warped.astype(np.float32) * alpha

    return result.astype(np.uint8)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python face_filter.py <base_image>")
        sys.exit(1)

    base_img = cv2.imread(sys.argv[1])
    if base_img is None:
        print(f"Cannot open image: {sys.argv[1]}")
        sys.exit(1)

    print("Loading model and detecting face in base image…")
    detector = make_detector()
    base_pts = get_pts(detector, base_img)
    if base_pts is None:
        print("No face detected in base image.")
        sys.exit(1)
    print("Ready — opening webcam.")

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Cannot open webcam.")
        sys.exit(1)

    # Drain a few frames — some drivers return black frames on first read
    for _ in range(3):
        cam.read()

    ret, frame = cam.read()
    if not ret:
        print("Webcam opened but returned no frame.")
        sys.exit(1)
    print(f"Webcam ready: {frame.shape[1]}x{frame.shape[0]}")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("Pad",  WINDOW, 20, 80, lambda _: None)
    cv2.createTrackbar("Blur", WINDOW,  8, 30, lambda _: None)

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        pad  = cv2.getTrackbarPos("Pad",  WINDOW)
        blur = cv2.getTrackbarPos("Blur", WINDOW)

        cam_pts = get_pts(detector, frame)
        if cam_pts is not None:
            out = composite(base_img, frame, base_pts, cam_pts, pad, blur)
        else:
            out = base_img.copy()   # no face in frame — show base unchanged

        cv2.imshow(WINDOW, out)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
