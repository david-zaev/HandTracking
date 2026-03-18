import cv2
import mediapipe as mp
import numpy as np
import time
import math
import ctypes
import threading
from ctypes import wintypes

# =============================================================================
# CONFIGURATION
# =============================================================================
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
TARGET_FPS = 60

# Smoothing (OneEuroFilter parameters)
# Beta: Slope of the cutoff. Increase to reduce lag during fast movement.
# MinCutoff: Minimum cutoff frequency. Decrease to reduce jitter during slow movement.
ONE_EURO_BETA = 1.2
ONE_EURO_MIN_CUTOFF = 0.5

# Interaction
PINCH_THRESHOLD = 0.04  # Normalized distance for click
SCROLL_THRESHOLD = 0.05 # Normalized distance for scroll activation
ACTIVE_REGION = 0.6     # Use center 60% of screen for mapping

# Visuals
DRAW_LANDMARKS = True
SHOW_FPS = True

# =============================================================================
# WINDOWS API (CTYPES) - HIGH PERFORMANCE INPUT
# =============================================================================
user32 = ctypes.windll.user32
INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800

class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG),
                ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.POINTER(wintypes.ULONG))]

class INPUT(ctypes.Structure):
    class _INPUT(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT)]
    _anonymous_ = ("_input",)
    _fields_ = [("type", wintypes.DWORD),
                ("_input", _INPUT)]

def _send_input(input_structure):
    user32.SendInput(1, ctypes.byref(input_structure), ctypes.sizeof(input_structure))

def move_mouse(x, y):
    # Convert screen coordinates to absolute normalized coordinates (0-65535)
    screen_w = user32.GetSystemMetrics(0)
    screen_h = user32.GetSystemMetrics(1)
    abs_x = int(x * 65535 / screen_w)
    abs_y = int(y * 65535 / screen_h)
    
    mi = MOUSEINPUT(dx=abs_x, dy=abs_y, mouseData=0, dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, time=0, dwExtraInfo=None)
    inp = INPUT(type=INPUT_MOUSE, mi=mi)
    _send_input(inp)

def mouse_down(left=True):
    flags = MOUSEEVENTF_LEFTDOWN if left else MOUSEEVENTF_RIGHTDOWN
    mi = MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=None)
    inp = INPUT(type=INPUT_MOUSE, mi=mi)
    _send_input(inp)

def mouse_up(left=True):
    flags = MOUSEEVENTF_LEFTUP if left else MOUSEEVENTF_RIGHTUP
    mi = MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=None)
    inp = INPUT(type=INPUT_MOUSE, mi=mi)
    _send_input(inp)

def scroll_mouse(amount):
    # amount: positive = up, negative = down
    mi = MOUSEINPUT(dx=0, dy=0, mouseData=int(amount), dwFlags=MOUSEEVENTF_WHEEL, time=0, dwExtraInfo=None)
    inp = INPUT(type=INPUT_MOUSE, mi=mi)
    _send_input(inp)

# =============================================================================
# ONE EURO FILTER - PROFESSIONAL SMOOTHING
# =============================================================================
class OneEuroFilter:
    def __init__(self, t0, x0, dx0=0.0, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.t_prev = t0
        self.x_prev = float(x0)
        self.dx_prev = float(dx0)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

    def smoothing_factor(self, t_e, cutoff):
        r = 2 * math.pi * cutoff * t_e
        return r / (r + 1)

    def exponential_smoothing(self, a, x, x_prev):
        return a * x + (1 - a) * x_prev

    def __call__(self, t, x):
        t_e = t - self.t_prev
        if t_e <= 0: return self.x_prev # Prevent division by zero if time doesn't advance

        # The filtered derivative of the signal.
        a_d = self.smoothing_factor(t_e, self.d_cutoff)
        dx = (x - self.x_prev) / t_e
        dx_hat = self.exponential_smoothing(a_d, dx, self.dx_prev)

        # The filtered signal.
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self.smoothing_factor(t_e, cutoff)
        x_hat = self.exponential_smoothing(a, x, self.x_prev)

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat

# =============================================================================
# THREADED CAMERA - LOWEST LATENCY
# =============================================================================
class ThreadedCamera:
    def __init__(self, src=0, width=640, height=480, fps=60):
        self.capture = cv2.VideoCapture(src)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.capture.set(cv2.CAP_PROP_FPS, fps)
        
        # Read first frame
        self.success, self.frame = self.capture.read()
        self.stopped = False
        self.lock = threading.Lock()
        
        # Start thread
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()

    def update(self):
        while not self.stopped:
            success, frame = self.capture.read()
            with self.lock:
                self.success = success
                if success:
                    self.frame = frame
            if not success:
                time.sleep(0.1) # Prevent busy loop on failure

    def read(self):
        with self.lock:
            return self.success, self.frame.copy() if self.success else None

    def release(self):
        self.stopped = True
        self.thread.join()
        self.capture.release()

# =============================================================================
# MAIN APPLICATION
# =============================================================================
def main():
    # Initialize Camera (Threaded)
    cap = ThreadedCamera(0, CAMERA_WIDTH, CAMERA_HEIGHT, TARGET_FPS)

    # Initialize MediaPipe
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        max_num_hands=1,
        model_complexity=0, # 0 = Lite (Fastest), 1 = Full (Default)
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )
    mp_draw = mp.solutions.drawing_utils

    # Screen Size
    screen_w = user32.GetSystemMetrics(0)
    screen_h = user32.GetSystemMetrics(1)

    # State
    t_start = time.time()
    filter_x = OneEuroFilter(t_start, 0, min_cutoff=ONE_EURO_MIN_CUTOFF, beta=ONE_EURO_BETA)
    filter_y = OneEuroFilter(t_start, 0, min_cutoff=ONE_EURO_MIN_CUTOFF, beta=ONE_EURO_BETA)
    
    is_left_down = False
    is_right_down = False
    last_click_time = 0
    
    prev_frame_time = 0
    
    print("Hand Tracking Started. Press 'q' to quit.")

    while True:
        success, frame = cap.read()
        if not success: break

        # Flip for mirror effect
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process Hands
        results = hands.process(rgb_frame)
        
        current_time = time.time()
        
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # --- 1. Get Coordinates ---
            # Index tip for cursor
            index_tip = hand_landmarks.landmark[8]
            thumb_tip = hand_landmarks.landmark[4]
            middle_tip = hand_landmarks.landmark[12]
            
            # --- 2. Map to Screen (with Active Region) ---
            # Remap x,y from [0.5-w/2, 0.5+w/2] to [0, 1]
            # This creates a "dead zone" at the edges so you don't have to reach too far
            
            # Center of active region is 0.5, 0.5
            # Width/Height of active region is ACTIVE_REGION
            
            min_active = (1.0 - ACTIVE_REGION) / 2.0
            max_active = 1.0 - min_active
            
            raw_x = np.interp(index_tip.x, (min_active, max_active), (0, 1))
            raw_y = np.interp(index_tip.y, (min_active, max_active), (0, 1))
            
            # --- 3. Smooth Coordinates ---
            smooth_x = filter_x(current_time, raw_x)
            smooth_y = filter_y(current_time, raw_y)
            
            target_screen_x = int(smooth_x * screen_w)
            target_screen_y = int(smooth_y * screen_h)
            
            # Clamp to screen
            target_screen_x = max(0, min(screen_w, target_screen_x))
            target_screen_y = max(0, min(screen_h, target_screen_y))
            
            # Move Mouse (Low Latency)
            move_mouse(target_screen_x, target_screen_y)
            
            # --- 4. Gesture Recognition ---
            
            # Distance between thumb and index (Left Click)
            dist_idx_thumb = math.hypot(index_tip.x - thumb_tip.x, index_tip.y - thumb_tip.y)
            
            # Distance between thumb and middle (Right Click)
            dist_mid_thumb = math.hypot(middle_tip.x - thumb_tip.x, middle_tip.y - thumb_tip.y)
            
            # Left Click Logic
            if dist_idx_thumb < PINCH_THRESHOLD:
                if not is_left_down:
                    mouse_down(left=True)
                    is_left_down = True
                    cv2.circle(frame, (int(index_tip.x * CAMERA_WIDTH), int(index_tip.y * CAMERA_HEIGHT)), 15, (0, 255, 0), cv2.FILLED)
            else:
                if is_left_down:
                    mouse_up(left=True)
                    is_left_down = False

            # Right Click Logic (Simple click, not drag)
            if dist_mid_thumb < PINCH_THRESHOLD:
                if not is_right_down and (current_time - last_click_time) > 0.5: # Debounce
                    mouse_down(left=False)
                    mouse_up(left=False) # Instant click
                    is_right_down = True
                    last_click_time = current_time
                    cv2.circle(frame, (int(middle_tip.x * CAMERA_WIDTH), int(middle_tip.y * CAMERA_HEIGHT)), 15, (0, 0, 255), cv2.FILLED)
            else:
                is_right_down = False

            # --- 5. Visuals ---
            if DRAW_LANDMARKS:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
            # Draw Active Region Box
            h, w, _ = frame.shape
            cv2.rectangle(frame, 
                          (int(min_active * w), int(min_active * h)), 
                          (int(max_active * w), int(max_active * h)), 
                          (255, 255, 0), 2)

        # FPS Counter
        new_frame_time = time.time()
        fps = 1 / (new_frame_time - prev_frame_time) if prev_frame_time > 0 else 0
        prev_frame_time = new_frame_time
        
        if SHOW_FPS:
            cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Professional Hand Tracking", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
