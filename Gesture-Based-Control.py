import ctypes
import math
import time
from pathlib import Path
from urllib.request import urlretrieve

try:
    import cv2
except ImportError as exc:
    print("OpenCV (cv2) is not installed.")
    print('Run: .venv\\Scripts\\pip install -r requirements-gesture.txt')
    print('Then: .venv\\Scripts\\python Guesture.py')
    raise SystemExit(1) from exc

if not hasattr(cv2, "VideoCapture"):
    print("OpenCV (cv2) is installed incorrectly on this Python.")
    print("Use the project virtual environment instead:")
    print('  .venv\\Scripts\\python Guesture.py')
    print("Or double-click: run_gesture.bat")
    raise SystemExit(1)

import mediapipe as mp
import pyautogui
from comtypes import CLSCTX_ALL
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_PLAY_PAUSE = 0xB3
KEYEVENTF_KEYUP = 0x0002


def clamp(value, low, high):
    return max(low, min(high, value))


def map_range(value, in_min, in_max, out_min, out_max):
    if in_max - in_min == 0:
        return out_min
    ratio = (value - in_min) / (in_max - in_min)
    ratio = clamp(ratio, 0.0, 1.0)
    return out_min + ratio * (out_max - out_min)


def get_preview_size(frame_w, frame_h, screen_w, screen_h, max_ratio=0.75):
    max_w = int(screen_w * max_ratio)
    max_h = int(screen_h * max_ratio)
    scale = min(max_w / frame_w, max_h / frame_h, 1.0)
    return int(frame_w * scale), int(frame_h * scale), scale   
 


def send_media_key(vk_code):
    ctypes.windll.user32.keybd_event(vk_code, 0, 0, 0)
    ctypes.windll.user32.keybd_event(vk_code, 0, KEYEVENTF_KEYUP, 0)


def ensure_model_file():
    if MODEL_PATH.exists():
        return
    print("Downloading hand detection model...")
    urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")


def get_volume_controller():
    devices = AudioUtilities.GetSpeakers()
    # Support both old and new pycaw APIs.
    if hasattr(devices, "EndpointVolume"):
        return devices.EndpointVolume
    interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    return interface.QueryInterface(IAudioEndpointVolume)


def count_fingers(hand_landmarks, hand_label):
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    fingers = []

    thumb_tip_x = hand_landmarks[tips[0]].x
    thumb_pip_x = hand_landmarks[pips[0]].x
    fingers.append(thumb_tip_x < thumb_pip_x if hand_label == "Right" else thumb_tip_x > thumb_pip_x)

    for tip, pip in zip(tips[1:], pips[1:]):
        fingers.append(hand_landmarks[tip].y < hand_landmarks[pip].y)

    return sum(fingers), fingers


def classify_gesture(total_fingers, fingers_state):
    thumb, index, middle, ring, pinky = fingers_state
    if total_fingers == 0:
        return "Fist"
    if total_fingers == 5:
        return "Open Palm"
    if thumb and not index and not middle and not ring and not pinky:
        return "Thumbs Up"
    if index and middle and not thumb and not ring and not pinky:
        return "Peace"
    if index and not thumb and not middle and not ring and not pinky:
        return "Index"
    return "Unknown"


def distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def draw_hand(frame, hand_landmarks):
    h, w, _ = frame.shape
    points = []
    for lm in hand_landmarks:
        x, y = int(lm.x * w), int(lm.y * h)
        points.append((x, y))
        cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (255, 120, 0), 2)


def main():
    ensure_model_file()
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0

    screen_w, screen_h = pyautogui.size()
    volume = get_volume_controller()
    min_db, max_db, _ = volume.GetVolumeRange()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_tracking_confidence=0.6,
        running_mode=vision.RunningMode.VIDEO,
    )

    smooth_x, smooth_y = screen_w / 2, screen_h / 2
    click_down = False
    last_click_time = 0.0
    last_media_time = 0.0
    last_volume_db = None
    media_cooldown = 1.0
    click_cooldown = 0.35

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Error: Could not read frame.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(time.time() * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            status_lines = []
            now = time.time()
            

            for hand_landmarks, handedness_info in zip(result.hand_landmarks, result.handedness):
                label = handedness_info[0].category_name
                total, state = count_fingers(hand_landmarks, label)
                gesture = classify_gesture(total, state)
                draw_hand(frame, hand_landmarks)
                status_lines.append(f"{label}: {gesture}")

                index_tip = hand_landmarks[8]
                thumb_tip = hand_landmarks[4]
                pinch_dist = distance(index_tip, thumb_tip)

                if label == "Right":
                    target_x = map_range(index_tip.x, 0.05, 0.95, 0, screen_w)
                    target_y = map_range(index_tip.y, 0.05, 0.95, 0, screen_h)
                    smooth_x = smooth_x * 0.75 + target_x * 0.25
                    smooth_y = smooth_y * 0.75 + target_y * 0.25

                    if gesture in ("Index", "Peace", "Open Palm"):
                        pyautogui.moveTo(int(smooth_x), int(smooth_y))

                    if pinch_dist < 0.035 and not click_down and (now - last_click_time) > click_cooldown:
                        pyautogui.click()
                        click_down = True
                        last_click_time = now
                    elif pinch_dist > 0.055:
                        click_down = False

                if label == "Left":
                    # Volume control with thumb-index distance.
                    target_db = map_range(pinch_dist, 0.02, 0.25, min_db, max_db)
                    if last_volume_db is None or abs(target_db - last_volume_db) > 1.0:
                        volume.SetMasterVolumeLevel(target_db, None)
                        last_volume_db = target_db

                    # Media controls with left-hand gestures and cooldown.
                    if (now - last_media_time) > media_cooldown:
                        if gesture == "Peace":
                            send_media_key(VK_MEDIA_PLAY_PAUSE)
                            last_media_time = now
                        elif gesture == "Thumbs Up":
                            send_media_key(VK_MEDIA_NEXT_TRACK)
                            last_media_time = now
                        elif gesture == "Fist":
                            send_media_key(VK_MEDIA_PREV_TRACK)
                            last_media_time = now

            cv2.putText(frame, "Q: Quit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 255, 255), 2)
            cv2.putText(frame, "Right hand: mouse + pinch click", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 230, 0), 2)
            cv2.putText(frame, "Left hand: volume + media", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 230, 0), 2)

            for i, line in enumerate(status_lines[:2]):
                cv2.putText(frame, line, (10, 120 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            cv2.imshow("Gesture Control - Mouse / Volume / Media", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
