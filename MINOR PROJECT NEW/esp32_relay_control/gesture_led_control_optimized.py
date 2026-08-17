import cv2
import mediapipe as mp
import requests
import numpy as np
import math
import time
from collections import deque

# ============================================================
# ESP32-CAM STREAM
# ============================================================
ESP32_CAM_URL = "http://10.115.230.145:81/stream"

# ============================================================
# ESP32 RELAY/LED CONTROLLER
# ============================================================
ESP32_RELAY_IP = "10.115.230.158"   # <-- EDIT: IP printed by the relay ESP32
LED_ON_URL  = f"http://{ESP32_RELAY_IP}/led/on"
LED_OFF_URL = f"http://{ESP32_RELAY_IP}/led/off"

led_state = None  # None = unknown, True = on, False = off


def set_led(on: bool):
    """Send an HTTP command to the relay ESP32 to turn the LED on/off."""
    global led_state

    if led_state == on:
        return

    url = LED_ON_URL if on else LED_OFF_URL

    try:
        requests.get(url, timeout=2)
        led_state = on
        print("LED ->", "ON" if on else "OFF")

    except Exception as e:
        print("Failed to reach relay ESP32:", e)


# ============================================================
# MEDIAPIPE SETUP
#
# OPTIMIZATION 1: VIDEO running mode instead of IMAGE mode.
# IMAGE mode re-detects the hand from scratch every single
# frame with no memory of the past. VIDEO mode lets MediaPipe
# track the hand across frames using timestamps, which gives
# noticeably steadier landmarks (less jitter) and better
# recovery when the hand briefly moves fast or partially
# leaves frame. Requires passing an increasing timestamp_ms
# to detect_for_video() on every frame.
# ============================================================
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)

hands = HandLandmarker.create_from_options(options)
_start_time = time.time()


def get_timestamp_ms():
    return int((time.time() - _start_time) * 1000)


# ============================================================
# CONNECT TO ESP32-CAM
# ============================================================
print("Connecting to ESP32-CAM...")

try:
    response = requests.get(ESP32_CAM_URL, stream=True, timeout=(5, 10))
    print("ESP32-CAM connected!")
    print("Status:", response.status_code)

except Exception as e:
    print("ESP32-CAM connection failed:")
    print(e)
    hands.close()
    exit()

# ============================================================
# STABILITY SETTINGS
# ============================================================
gesture_history = deque(maxlen=9)
STABLE_FRAMES = 6
last_confirmed_gesture = None

# OPTIMIZATION 4: extra smoothing layer on the raw finger count
# itself (median of recent counts), independent of the gesture
# name voting below. This cleans up single noisy frames before
# they ever get turned into a gesture label.
finger_count_history = deque(maxlen=5)


# ============================================================
# DISTANCE / ANGLE HELPERS
# ============================================================
def distance(p1, p2):
    return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2)


def angle(a, b, c):
    ba_x, ba_y = a.x - b.x, a.y - b.y
    bc_x, bc_y = c.x - b.x, c.y - b.y
    dot_product = ba_x * bc_x + ba_y * bc_y
    magnitude_ba = math.sqrt(ba_x ** 2 + ba_y ** 2)
    magnitude_bc = math.sqrt(bc_x ** 2 + bc_y ** 2)

    if magnitude_ba == 0 or magnitude_bc == 0:
        return 0

    cosine = dot_product / (magnitude_ba * magnitude_bc)
    cosine = max(-1, min(1, cosine))
    return math.degrees(math.acos(cosine))


def normalized_distance(p1, p2, ref_size):
    if ref_size == 0:
        return 0
    return distance(p1, p2) / ref_size


# ============================================================
# FINGER COUNTING (OPTIMIZED)
#
# OPTIMIZATION 2: each finger now requires BOTH the MCP-joint
# angle AND the PIP-joint angle to be straight, not just one.
# A finger that's curled at the base knuckle but happens to
# look straight at the middle knuckle (or vice versa) used to
# slip through as "extended" - checking both joints fixes that.
#
# OPTIMIZATION 3: distances are now measured from the PALM
# CENTER (average of the four base knuckles) instead of the
# wrist alone. The wrist point moves around a lot relative to
# the fingers when the hand tilts or rotates toward the
# camera; the palm center stays much more stable, so the
# extended/curled threshold behaves consistently regardless
# of hand orientation.
# ============================================================
def count_fingers(lm):
    wrist = lm[0]
    index_mcp, middle_mcp, ring_mcp, pinky_mcp = lm[5], lm[9], lm[13], lm[17]

    palm_center_x = (index_mcp.x + middle_mcp.x + ring_mcp.x + pinky_mcp.x) / 4
    palm_center_y = (index_mcp.y + middle_mcp.y + ring_mcp.y + pinky_mcp.y) / 4
    palm_center_z = (index_mcp.z + middle_mcp.z + ring_mcp.z + pinky_mcp.z) / 4

    class Pt:
        def __init__(self, x, y, z):
            self.x, self.y, self.z = x, y, z

    palm_center = Pt(palm_center_x, palm_center_y, palm_center_z)

    hand_size = distance(wrist, middle_mcp)
    if hand_size == 0:
        return 0, [0, 0, 0, 0, 0]

    def finger_extended(mcp_i, pip_i, dip_i, tip_i):
        mcp, pip, dip, tip = lm[mcp_i], lm[pip_i], lm[dip_i], lm[tip_i]

        angle_at_mcp = angle(wrist, mcp, pip)
        angle_at_pip = angle(mcp, pip, tip)

        tip_dist = normalized_distance(tip, palm_center, hand_size)
        pip_dist = normalized_distance(pip, palm_center, hand_size)

        return (
            angle_at_mcp > 155
            and angle_at_pip > 155
            and tip_dist > pip_dist * 1.15
        )

    index_extended = finger_extended(5, 6, 7, 8)
    middle_extended = finger_extended(9, 10, 11, 12)
    ring_extended = finger_extended(13, 14, 15, 16)
    pinky_extended = finger_extended(17, 18, 19, 20)

    # --------------------------------------------------------
    # THUMB - handled separately since it doesn't bend the same
    # way as the other four fingers.
    # --------------------------------------------------------
    thumb_angle = angle(lm[1], lm[2], lm[4])
    thumb_to_index = normalized_distance(lm[4], lm[5], hand_size)
    thumb_to_palm = normalized_distance(lm[4], palm_center, hand_size)
    thumb_extended = (
        thumb_angle > 130
        and thumb_to_index > 0.4
        and thumb_to_palm > 0.45
    )

    fingers = [
        1 if thumb_extended else 0,
        1 if index_extended else 0,
        1 if middle_extended else 0,
        1 if ring_extended else 0,
        1 if pinky_extended else 0
    ]

    return sum(fingers), fingers


def gesture_from_count(count):
    return {
        0: "FIST",
        1: "ONE",
        2: "TWO",
        3: "THREE",
        4: "FOUR",
        5: "OPEN_PALM"
    }.get(count, "UNKNOWN")


# ============================================================
# DRAW HAND LANDMARKS
# ============================================================
def draw_hand(frame, lm):
    h, w, _ = frame.shape
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17)
    ]

    for start, end in connections:
        x1, y1 = int(lm[start].x * w), int(lm[start].y * h)
        x2, y2 = int(lm[end].x * w), int(lm[end].y * h)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)

    for point in lm:
        x, y = int(point.x * w), int(point.y * h)
        cv2.circle(frame, (x, y), 2, (0, 0, 255), -1)


# ============================================================
# MAIN LOOP
# ============================================================
buffer = b""
print("Starting hand detection...")
print("Press ESC to exit.")

for chunk in response.iter_content(chunk_size=4096):
    if not chunk:
        continue

    buffer += chunk
    start = buffer.find(b"\xff\xd8")
    if start == -1:
        continue

    end = buffer.find(b"\xff\xd9", start + 2)
    if end == -1:
        continue

    jpg = buffer[start:end + 2]
    buffer = buffer[end + 2:]

    if not jpg:
        continue

    frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        continue

    frame = cv2.flip(frame, -1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = hands.detect_for_video(mp_image, get_timestamp_ms())

    hand_detected = False
    raw_finger_count = 0
    current_gesture = "NO HAND"

    if result.hand_landmarks:
        hand_detected = True
        lm = result.hand_landmarks[0]
        draw_hand(frame, lm)
        raw_finger_count, finger_states = count_fingers(lm)

    if hand_detected:
        finger_count_history.append(raw_finger_count)
        sorted_counts = sorted(finger_count_history)
        finger_count = sorted_counts[len(sorted_counts) // 2]  # median
        current_gesture = gesture_from_count(finger_count)
    else:
        finger_count_history.clear()
        finger_count = 0

    if hand_detected:
        gesture_history.append(current_gesture)
    else:
        gesture_history.clear()

    confirmed_gesture = "NO HAND"

    if len(gesture_history) >= STABLE_FRAMES:
        candidate = max(set(gesture_history), key=gesture_history.count)
        occurrences = gesture_history.count(candidate)

        if occurrences >= STABLE_FRAMES:
            confirmed_gesture = candidate

            if confirmed_gesture != last_confirmed_gesture:
                print("CONFIRMED COMMAND:", confirmed_gesture)
                last_confirmed_gesture = confirmed_gesture

                if confirmed_gesture == "OPEN_PALM":
                    set_led(True)
                elif confirmed_gesture == "FIST":
                    set_led(False)

    frame = cv2.resize(frame, (960, 540))

    status = "HAND DETECTED" if hand_detected else "NO HAND"
    status_color = (0, 255, 0) if hand_detected else (0, 0, 255)

    cv2.putText(frame, status, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
    cv2.putText(frame, f"Fingers: {finger_count}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, f"Gesture: {current_gesture}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Confirmed: {confirmed_gesture}", (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    led_text = "UNKNOWN" if led_state is None else ("ON" if led_state else "OFF")
    cv2.putText(frame, f"LED: {led_text}", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

    cv2.imshow("ESP32-CAM Hand Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

response.close()
hands.close()
cv2.destroyAllWindows()
print("Program stopped.")
