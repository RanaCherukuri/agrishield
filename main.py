import cv2
import os
import numpy as np
import urllib.request
import mediapipe as mp

mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(
    model_selection=1,   # long-range, better for small/far faces
    min_detection_confidence=0.4
)

# ------------------------------
# 2. Start camera
# ------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not available — enable Python/Terminal in macOS privacy settings.")
    exit()

print("Camera running. Press SPACE to toggle blur, Q to quit.")

# ------------------------------
# 3. Toggle state
# ------------------------------

blur_enabled = True

# ------------------------------
# 4. Circle blur function
# ------------------------------

def circular_blur(frame, x, y, w, h):
    # expand region to avoid square edge artifacts
    pad = int(min(w, h) * 0.25)
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(frame.shape[1], x + w + pad)
    y1 = min(frame.shape[0], y + h + pad)

    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return

    h_roi, w_roi, _ = roi.shape
    size = min(w_roi, h_roi)

    # --- Strong pixelation ---
    pixel_size = max(8, size // 10)
    small = cv2.resize(roi, (w_roi // pixel_size, h_roi // pixel_size),
                       interpolation=cv2.INTER_LINEAR)
    pixelated = cv2.resize(small, (w_roi, h_roi),
                            interpolation=cv2.INTER_NEAREST)

    # --- Heavy blur on top of pixelation ---
    blurred = cv2.GaussianBlur(pixelated, (99, 99), 50)

    # --- Random spatial jitter for scrambling ---
    jitter_x = np.random.randint(-4, 5)
    jitter_y = np.random.randint(-4, 5)
    M = np.float32([[1, 0, jitter_x], [0, 1, jitter_y]])
    scrambled = cv2.warpAffine(blurred, M, (w_roi, h_roi))

    # --- Face-conforming oval mask with edge kill ---
    yy, xx = np.mgrid[:h_roi, :w_roi]

    # face center within padded ROI
    fx = (x - x0) + w / 2
    fy = (y - y0) + h / 2

    # ellipse radii matched to face shape
    rx = w * 0.75
    ry = h * 0.95

    norm = ((xx - fx) / rx) ** 2 + ((yy - fy) / ry) ** 2
    mask = np.zeros_like(norm, dtype=np.float32)

    # solid oval core
    mask[norm <= 1.0] = 1.0

    # smooth feather region
    feather = (norm > 1.0) & (norm < 1.8)
    mask[feather] = 1.0 - (norm[feather] - 1.0) / 0.8

    # hard guarantee: mask -> 0 near ROI edges (kills square)
    edge_dist = np.minimum.reduce([
        xx, yy,
        w_roi - xx - 1,
        h_roi - yy - 1
    ])
    edge_fade = np.clip(edge_dist / (0.25 * size), 0, 1)
    mask *= edge_fade

    # final smoothing
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=16, sigmaY=16)
    mask = np.clip(mask, 0, 1)

    mask_3ch = cv2.merge([
        (mask * 255).astype(np.uint8),
        (mask * 255).astype(np.uint8),
        (mask * 255).astype(np.uint8)
    ])

    face_result = (
        scrambled * (mask_3ch / 255.0) +
        roi * (1 - mask_3ch / 255.0)
    ).astype("uint8")

    frame[y0:y1, x0:x1] = face_result


# ------------------------------
# 5. Main loop
# ------------------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # light denoise = less false positives
    frame_clean = cv2.bilateralFilter(frame, 9, 75, 75)

    rgb = cv2.cvtColor(frame_clean, cv2.COLOR_BGR2RGB)

    # upscale frame to detect distant/small faces
    scale = 1.5
    rgb_up = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    # Note: bounding box must be mapped back using MediaPipe location_data.relative_bounding_box
    # multiplied by original frame width/height, ignoring scaling artifacts.
    results = face_detector.process(rgb_up)

    if results.detections:
        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            h_img, w_img, _ = frame.shape

            # Proper MediaPipe bounding box mapping without dividing by scale
            x = int(bbox.xmin * w_img)
            y = int(bbox.ymin * h_img)
            w = int(bbox.width * w_img)
            h = int(bbox.height * h_img)

            # clamp to frame boundaries
            x = max(0, x)
            y = max(0, y)
            w = min(w, w_img - x)
            h = min(h, h_img - y)

            if blur_enabled:
                circular_blur(frame, x, y, w, h)
            else:
                # proximity estimation based on face box area
                face_area = w * h
                frame_area = frame.shape[0] * frame.shape[1]
                ratio = face_area / frame_area

                # map ratio to color (red = far, yellow = mid, green = close)
                if ratio < 0.02:
                    color = (0, 0, 255)      # red (far)
                elif ratio < 0.06:
                    color = (0, 255, 255)    # yellow (medium)
                else:
                    color = (0, 255, 0)      # green (close)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    cv2.imshow("Face Blur", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):
        blur_enabled = not blur_enabled
        print("Blur ON" if blur_enabled else "Blur OFF")

    if key == ord('q'):
        break

face_detector.close()
cap.release()
cv2.destroyAllWindows()