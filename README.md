<div align="center">
  <h1>🖐️ Hand Tracking Mouse Control</h1>
  <p>A Python-based application that lets you control your computer's mouse using hand gestures, powered by MediaPipe and OpenCV.</p>

  [![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
  [![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)](https://opencv.org/)
  [![MediaPipe](https://img.shields.io/badge/MediaPipe-0.8+-orange.svg)](https://mediapipe.dev/)
</div>

<br />

## ✨ Features

- **Cursor Control**: Move the mouse seamlessly by tracing your index finger in the air.
- **Gesture Clicking**:
  - **Left Click**: Pinch your thumb and index finger together.
  - **Right Click**: Pinch your thumb and middle finger together (Pro version only).
- **Pro Tracking Engine (`tracking.py`)**: Includes low-latency input using Windows `ctypes` and advanced smoothing with the **OneEuroFilter** to completely eliminate cursor jitter.
- **Active Region Mapping**: Automatically maps the center of your webcam's view to your entire screen, preventing you from having to overreach.
- **Multi-Threading**: Ensures high framerates and uninterrupted camera reads.

## 🚀 Getting Started

### Prerequisites

You will need Python 3 installed. Then, install the required dependencies:

```bash
pip install opencv-python mediapipe numpy pyautogui
```

### Running the Application

There are two versions of the tracker included. The "Pro" tracker is recommended as it has significantly lower latency and better smoothing.

**Run the pro tracker:**
```bash
python tracking.py
```

**Run the basic tracker (uses PyAutoGUI):**
```bash
python hand_mouse_control.py
```

## 🛠️ Configuration

You can easily adjust the sensitivity, smoothing parameters, and active regions by modifying the configuration section at the top of either script:

```python
# Smoothing (OneEuroFilter parameters)
ONE_EURO_BETA = 1.2
ONE_EURO_MIN_CUTOFF = 0.5

# Interaction
PINCH_THRESHOLD = 0.04  # Normalized distance for click
ACTIVE_REGION = 0.6     # Use center 60% of screen for mapping
```

## 📜 License
This project is open-source and available under the standard MIT License.
