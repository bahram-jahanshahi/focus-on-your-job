# Focus On Your JOB

Focus On Your JOB is a small desktop app that captures webcam frames and uses an object-detection model (YOLOv8) to infer whether the user is focused, on their phone, or away. It maintains a short rolling history of detected states and reports a simple focus score.

## How it works

- The app captures frames from the default webcam using OpenCV.
- It runs YOLOv8 (the lightweight `yolov8n` model by default) on periodic frames to detect objects such as `person` and `cell phone`.
- Detections are converted into one of four high-level states: `FOCUSED`, `ON_PHONE`, `AWAY`, or `UNCERTAIN`.
- A `FocusTracker` keeps a time-windowed history (default 300s) and computes a focus score in [0,1] where `FOCUSED` counts as 1 and `ON_PHONE` counts as 0.
- The UI overlays the current state and focus score on the camera preview and prints simple console notifications when phone usage is high.

## Features

- Live webcam preview with state overlay.
- Lightweight detection using YOLOv8-nano for reasonable speed on consumer hardware.
- Rolling focus score and short-term phone-usage notification.
- Minimal, easy-to-read implementation in `main.py` that you can extend.

## Requirements

- Python 3.8+
- The project uses `ultralytics` (YOLOv8) and `opencv-python`.

Install (recommended in a virtualenv):

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install ultralytics opencv-python
```

Note: `ultralytics` will download the YOLOv8 weights (e.g. `yolov8n.pt`) automatically on first run. On some platforms you may need to install `torch` separately; follow ultralytics installation notes if required.

## Run

Start the app from the repository root:

```bash
python main.py
```

- The window shows the camera feed with the current state and focus score.
- Press `q` to quit.

## Configuration notes

- `FocusTracker(window_seconds=300)` controls how much history is used for the focus score (default 5 minutes).
- Detection runs at ~1 FPS by default (`target_interval = 1.0`) to reduce CPU usage; adjust in `main.py` if you need different responsiveness.
- Confidence thresholds for person/phone detection are configurable inside `classify_state_from_yolo`.

## Privacy

This app processes live camera frames locally and does not upload frames anywhere by default. If you modify the code to send frames or metadata over the network, make sure to obtain user consent and secure data in transit and at rest.

## Extending the project

- Add logging or persistent session history export.
- Replace YOLO-based heuristics with a learnable classifier for head/eye-pose or gaze estimation.
- Integrate with notification systems, task managers, or editor plugins.

## Contributing

Contributions welcome. Open issues for bugs or feature requests and submit PRs with tests where appropriate.

## License

Add a `LICENSE` file to choose a license (MIT/Apache-2.0 are common choices).