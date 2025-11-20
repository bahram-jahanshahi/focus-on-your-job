import time
from collections import deque

import cv2
from transformers import pipeline

# ---- Hugging Face object detection setup ----

# You can change model to another COCO-trained detector later.
od_pipe = pipeline(
    "object-detection",
    model="facebook/detr-resnet-50",  # or any COCO detector
    device="cpu"  # set to 0 if you have a GPU and CUDA
)

STATE_FOCUSED = "FOCUSED"
STATE_ON_PHONE = "ON_PHONE"
STATE_AWAY = "AWAY"
STATE_UNCERTAIN = "UNCERTAIN"


class FocusTracker:
    def __init__(self, window_seconds=300):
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
        Returns average focus in [0,1] over the window.
        FOCUSED = 1, ON_PHONE = 0, AWAY ignored (or treated as 0 depending on design).
        """
        values = []
        for ts, state in self.history:
            if state == STATE_FOCUSED:
                values.append(1.0)
            elif state == STATE_ON_PHONE:
                values.append(0.0)
            # You can decide to treat AWAY as 0.0, or ignore it.
        if not values:
            return None
        return sum(values) / len(values)


def classify_state_from_detections(dets, person_score_thresh=0.6, phone_score_thresh=0.6):
    """
    dets: list of dicts from HF object-detection pipeline:
          [{'score': ..., 'label': 'person', 'box': {...}}, ...]
    """
    has_person = False
    has_phone = False

    for d in dets:
        label = d["label"].lower()
        score = float(d["score"])
        if label == "person" and score >= person_score_thresh:
            has_person = True
        elif label in {"cell phone", "mobile phone", "phone"} and score >= phone_score_thresh:
            has_phone = True

    if not has_person:
        return STATE_AWAY
    if has_person and has_phone:
        return STATE_ON_PHONE
    if has_person and not has_phone:
        return STATE_FOCUSED

    return STATE_UNCERTAIN


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    focus_tracker = FocusTracker(window_seconds=300)
    last_notify_time = 0

    # Process at ~1 FPS to keep CPU usage reasonable
    target_interval = 1.0  # seconds
    last_infer_time = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        now = time.time()
        state = None

        # Only run the detector once per second (or so)
        if now - last_infer_time >= target_interval:
            last_infer_time = now

            # Resize for speed if you want
            small_frame = cv2.resize(frame, (640, 480))
            # HF pipeline can take numpy array (H, W, C) in RGB or BGR, depending on model.
            # DETR expects RGB, so convert:
            rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            dets = od_pipe(rgb_frame)

            state = classify_state_from_detections(dets)
            focus_tracker.add_state(state)

        # If we didn't run inference this iteration, just use last known state
        if not state and focus_tracker.history:
            state = focus_tracker.history[-1][1]
        elif not state:
            state = STATE_UNCERTAIN

        score = focus_tracker.focus_score()
        if score is not None:
            text = f"{state} | focus={score:.2f}"
        else:
            text = state

        # Draw text overlay on the original frame
        cv2.putText(frame, text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("HF FocusCam (debug)", frame)

        # Simple "you are distracted" notification logic:
        # look at last 20s of states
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
