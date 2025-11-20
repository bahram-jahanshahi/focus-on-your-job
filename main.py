import time
from collections import deque

import cv2
from ultralytics import YOLO


# ---------- States ----------

STATE_FOCUSED = "FOCUSED"
STATE_ON_PHONE = "ON_PHONE"
STATE_AWAY = "AWAY"
STATE_UNCERTAIN = "UNCERTAIN"


class FocusTracker:
    def __init__(self, window_seconds=300):
        """
        Keep a rolling history of states over the last `window_seconds` seconds.
        """
        self.window_seconds = window_seconds
        self.history = deque()  # list of (timestamp, state)

    def add_state(self, state: str):
        ts = time.time()
        self.history.append((ts, state))
        self._trim()

    def _trim(self):
        cutoff = time.time() - self.window_seconds
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

    def focus_score(self):
        """
        Average focus in [0, 1] over the window.
        FOCUSED = 1, ON_PHONE = 0, AWAY/UNCERTAIN ignored (for now).
        """
        values = []
        for ts, state in self.history:
            if state == STATE_FOCUSED:
                values.append(1.0)
            elif state == STATE_ON_PHONE:
                values.append(0.0)
        if not values:
            return None
        return sum(values) / len(values)


def classify_state_from_yolo(results, model_names,
                             person_conf_thresh=0.5,
                             phone_conf_thresh=0.5):
    """
    Convert YOLOv8 detections into our high-level state.

    results: a single `results` object from YOLO (results[0])
    model_names: dict {class_id: class_name}
    """
    has_person = False
    has_phone = False

    if results.boxes is None or len(results.boxes) == 0:
        return STATE_AWAY

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = str(model_names[cls_id]).lower()

        if label == "person" and conf >= person_conf_thresh:
            has_person = True
        # COCO class name is "cell phone", but we handle a few variants just in case.
        if ("phone" in label) and conf >= phone_conf_thresh:
            has_phone = True

    if not has_person:
        return STATE_AWAY
    if has_person and has_phone:
        return STATE_ON_PHONE
    if has_person and not has_phone:
        return STATE_FOCUSED

    return STATE_UNCERTAIN


def main():
    # Load YOLOv8 (nano version for speed)
    # This will auto-download yolov8n.pt the first time.
    model = YOLO("yolov8n.pt")
    model_names = model.names  # {id: name}

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    focus_tracker = FocusTracker(window_seconds=300)
    last_notify_time = 0

    # Run detection at ~1 FPS to keep CPU usage reasonable
    target_interval = 1.0  # seconds
    last_infer_time = 0.0
    last_state = STATE_UNCERTAIN

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        now = time.time()
        state = last_state

        # Only run YOLO inference every `target_interval` seconds
        if now - last_infer_time >= target_interval:
            last_infer_time = now

            # Resize for speed (YOLOv8 accepts arbitrary shapes, but 640 is default)
            # You can skip this if your cam already outputs ~640x480.
            # small_frame = cv2.resize(frame, (640, 480))
            small_frame = frame  # try original first, adjust later if slow

            # Run inference; get first result
            # `verbose=False` to avoid printing every frame
            results = model(small_frame, verbose=False)[0]

            state = classify_state_from_yolo(results, model_names)
            last_state = state
            focus_tracker.add_state(state)

        score = focus_tracker.focus_score()
        if score is not None:
            text = f"{state} | focus={score:.2f}"
        else:
            text = state

        # Draw overlay on frame
        cv2.putText(frame, text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("YOLOv8 FocusCam", frame)

        # Simple "you're on your phone a lot" notification:
        recent = [(t, s) for t, s in focus_tracker.history if now - t < 20]
        if recent:
            on_phone_ratio = sum(1 for t, s in recent if s == STATE_ON_PHONE) / len(recent)
            if on_phone_ratio > 0.6 and now - last_notify_time > 30:
                print("⚠️ Looks like you're on your phone a lot. Time to refocus? 😊")
                last_notify_time = now

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
