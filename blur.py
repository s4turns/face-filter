import os
import urllib.request
import cv2
import mediapipe as mp
import pyvirtualcam

# Setup tracking model details
MODEL_FILE = 'blaze_face_short_range.tflite'
MODEL_URL = 'https://googleapis.com'

# Download the model file if it is missing
if not os.path.exists(MODEL_FILE):
    print(f"Downloading required model file '{MODEL_FILE}'...")
    try:
        req = urllib.request.Request(MODEL_URL, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            with open(MODEL_FILE, 'wb') as out_file:
                out_file.write(response.read())
        print("Download complete!")
    except Exception as e:
        print(f"\n[!] Automatic download failed: {e}")
        exit(1)

# Initialize the MediaPipe Tasks options layout
BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode

absolute_model_path = os.path.abspath(MODEL_FILE)
options = FaceDetectorOptions(
    base_options=BaseOptions(model_asset_path=absolute_model_path),
    running_mode=VisionRunningMode.IMAGE
)

# Initialize video capture
cap = cv2.VideoCapture(0)

width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = int(cap.get(cv2.CAP_PROP_FPS))
if fps == 0: fps = 30 

print(f"Starting virtual camera stream at {width}x{height} @ {fps} FPS...")

with FaceDetector.create_from_options(options) as detector:
    with pyvirtualcam.Camera(width=width, height=height, fps=fps, fmt=pyvirtualcam.PixelFormat.BGR) as vcam:
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = detector.detect(mp_image)

            if detection_result.detections:
                for detection in detection_result.detections:
                    bbox = detection.bounding_box
                    x, y, box_w, box_h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height

                    # --- ENLARGE AND SHIFT UPWARD ---
                    # Keep the broad 30% horizontal padding for ears/cheeks
                    padding_w = int(box_w * 0.30)
                    
                    # Add extra massive vertical height (50%) to cover the skull
                    padding_h = int(box_h * 0.50)
                    
                    # Shift the starting 'y' coordinate up significantly higher than the center point
                    x = x - (padding_w // 2)
                    y = y - int(box_h * 0.40) # Pushes the top edge way up
                    
                    box_w = box_w + padding_w
                    box_h = box_h + padding_h

                    # Clamp pixel bounds inside the camera's resolution limits
                    x, y = max(0, x), max(0, y)
                    x2, y2 = min(width, x + box_w), min(height, y + box_h)

                    face_roi = frame[y:y2, x:x2]

                    if face_roi.size > 0:
                        # --- LARGER PIXELS ---
                        # Shrinking to 8x8 instead of 16x16 makes the blocks significantly larger
                        small_face = cv2.resize(face_roi, (8, 8), interpolation=cv2.INTER_LINEAR)
                        pixelated_face = cv2.resize(small_face, (x2 - x, y2 - y), interpolation=cv2.INTER_NEAREST)
                        frame[y:y2, x:x2] = pixelated_face

            vcam.send(frame)
            vcam.sleep_until_next_frame()

cap.release()
