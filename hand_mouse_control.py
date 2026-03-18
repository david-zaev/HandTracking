import cv2
import mediapipe as mp
import pyautogui
import math
import time

# ===== CONFIGURATION =====
MAX_NUM_HANDS = 1
DETECTION_CONFIDENCE = 0.7
TRACKING_CONFIDENCE = 0.7

# Cursor smoothing (0–1): smaller = smoother (more lag)
CURSOR_ALPHA = 0.30

# Ignore tiny movements below this distance (pixels)
MIN_CURSOR_MOVE = 2

# Only middle region of the camera is used for mapping (for better control)
ACTIVE_REGION_MARGIN = 0.10  # 10% border

# Pinch (thumb–index) threshold for click
PINCH_THRESHOLD = 0.05  # normalized distance

# Click debounce (seconds between clicks)
CLICK_COOLDOWN = 0.25

# Camera settings
FLIP_CAMERA = True
CAM_WIDTH = 640
CAM_HEIGHT = 480
# =========================

pyautogui.FAILSAFE = False
screen_width, screen_height = pyautogui.size()

mp_hands = mp.solutions.hands


def clamp(v, vmin, vmax):
    return max(vmin, min(vmax, v))


def normalized_to_screen_with_active_region(x_norm, y_norm):
    """
    Use only the central ACTIVE_REGION of the camera for mapping.
    Outside that region, position is clamped.
    """
    margin = ACTIVE_REGION_MARGIN
    inner_min = margin
    inner_max = 1.0 - margin

    x_clamped = clamp(x_norm, inner_min, inner_max)
    y_clamped = clamp(y_norm, inner_min, inner_max)

    x_inner = (x_clamped - inner_min) / (inner_max - inner_min)
    y_inner = (y_clamped - inner_min) / (inner_max - inner_min)

    x_screen = int(x_inner * screen_width)
    y_screen = int(y_inner * screen_height)
    return x_screen, y_screen


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)  # many webcams ignore this, but we ask anyway

    if not cap.isOpened():
        print("Could not open camera.")
        return

    with mp_hands.Hands(
        max_num_hands=MAX_NUM_HANDS,
        min_detection_confidence=DETECTION_CONFIDENCE,
        min_tracking_confidence=TRACKING_CONFIDENCE,
        model_complexity=0  # 0 = fastest, 1 = more accurate but slower
    ) as hands:

        # Cursor state
        filtered_x, filtered_y = pyautogui.position()

        # Pinch click state
        last_pinch = False
        last_click_time = 0.0

        # FPS monitoring
        last_time = time.time()
        smooth_fps = 0.0

        print("Running: hand = cursor, pinch = left click. Press 'q' to quit.")

        while True:
            success, frame = cap.read()
            if not success:
                print("Failed to read frame.")
                break

            if FLIP_CAMERA:
                frame = cv2.flip(frame, 1)

            frame_h, frame_w, _ = frame.shape

            # Convert to RGB and run MediaPipe Hands
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb.flags.writeable = False
            result = hands.process(frame_rgb)

            hand_landmarks = None
            if result.multi_hand_landmarks:
                # Just use the first detected hand
                hand_landmarks = result.multi_hand_landmarks[0]

            if hand_landmarks:
                # Index tip = 8, thumb tip = 4
                index_tip = hand_landmarks.landmark[8]
                thumb_tip = hand_landmarks.landmark[4]

                x_norm = index_tip.x
                y_norm = index_tip.y

                # Visual fingertip dot (cheap)
                cx = int(x_norm * frame_w)
                cy = int(y_norm * frame_h)
                cv2.circle(frame, (cx, cy), 6, (0, 255, 0), cv2.FILLED)

                # Map to screen coords (active region)
                target_x, target_y = normalized_to_screen_with_active_region(x_norm, y_norm)

                # Smooth cursor
                filtered_x = int(CURSOR_ALPHA * target_x + (1.0 - CURSOR_ALPHA) * filtered_x)
                filtered_y = int(CURSOR_ALPHA * target_y + (1.0 - CURSOR_ALPHA) * filtered_y)

                # Move cursor if movement is big enough
                current_pos = pyautogui.position()
                dx = filtered_x - current_pos.x
                dy = filtered_y - current_pos.y
                dist = math.hypot(dx, dy)

                if dist > MIN_CURSOR_MOVE:
                    pyautogui.moveTo(filtered_x, filtered_y)

                # ----- Pinch detection (quick click) -----
                dx_pinch = index_tip.x - thumb_tip.x
                dy_pinch = index_tip.y - thumb_tip.y
                pinch_dist = math.hypot(dx_pinch, dy_pinch)
                is_pinch = pinch_dist < PINCH_THRESHOLD

                now = time.time()
                # Rising edge + cooldown = one click
                if is_pinch and not last_pinch:
                    if now - last_click_time > CLICK_COOLDOWN:
                        pyautogui.click()
                        last_click_time = now

                last_pinch = is_pinch

                # UI debug
                state_text = "PINCH (Click)" if is_pinch else "MOVE"
                cv2.putText(
                    frame,
                    state_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0) if is_pinch else (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                # Active region rectangle
                margin = ACTIVE_REGION_MARGIN
                x1 = int(margin * frame_w)
                y1 = int(margin * frame_h)
                x2 = int((1 - margin) * frame_w)
                y2 = int((1 - margin) * frame_h)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (120, 120, 120), 1)
            else:
                last_pinch = False
                cv2.putText(
                    frame,
                    "Show your hand to the camera",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            # ===== FPS calculation (full pipeline FPS = tracking FPS) =====
            now_time = time.time()
            dt = now_time - last_time
            last_time = now_time
            inst_fps = 1.0 / dt if dt > 0 else 0.0
            if smooth_fps == 0.0:
                smooth_fps = inst_fps
            else:
                smooth_fps = 0.9 * smooth_fps + 0.1 * inst_fps

            cv2.putText(
                frame,
                f"FPS: {smooth_fps:.1f}",
                (frame_w - 150, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Hand Mouse Control (Hands-only) - Press Q to quit", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
