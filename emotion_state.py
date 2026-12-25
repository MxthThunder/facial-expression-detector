"""Label smoothing and background analysis. No camera or model needed, so it can be tested."""
import threading
import time
from collections import deque

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


class EmotionSmoother:
    """Turns jumpy per-frame scores into a steady label.

    Scores are averaged over time. The label only changes when a new emotion leads
    by `margin` points for `hold` readings in a row.
    """

    def __init__(self, alpha=0.3, margin=8.0, hold=4):
        self.alpha, self.margin = alpha, margin
        self.scores = None
        self.label = "neutral"
        self._recent = deque(maxlen=hold)

    def update(self, raw):
        new = {e: float(raw.get(e, 0.0)) for e in EMOTIONS}
        if self.scores is None:
            self.scores = new
        else:
            self.scores = {e: self.alpha * new[e] + (1 - self.alpha) * self.scores[e] for e in EMOTIONS}
        first, second = sorted(self.scores.items(), key=lambda kv: kv[1], reverse=True)[:2]
        self._recent.append(first[0] if first[1] - second[1] >= self.margin else None)
        if len(self._recent) == self._recent.maxlen and len(set(self._recent)) == 1 and self._recent[0]:
            self.label = self._recent[0]
        return self.label

    def percentages(self):
        scores = self.scores or {e: 0.0 for e in EMOTIONS}
        total = sum(scores.values()) or 1.0
        return {e: 100 * s / total for e, s in scores.items()}


class BackgroundAnalyzer:
    """Runs a slow `analyze(frame)` on its own thread, always on the newest frame.

    The video loop calls `submit` and `latest`, and neither waits for the model.
    Frames that arrive while the model is busy replace each other, so results
    never fall behind the camera.
    """

    def __init__(self, analyze, min_interval=0.0):
        self._analyze, self._min_interval = analyze, min_interval
        self._ready = threading.Condition()
        self._frame = self._result = self._error = None
        self._count, self._running = 0, True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, frame):
        with self._ready:
            self._frame = frame
            self._ready.notify()

    def latest(self):
        """(number of results so far, newest result, last error)"""
        with self._ready:
            return self._count, self._result, self._error

    def stop(self, timeout=5.0):
        with self._ready:
            self._running = False
            self._ready.notify()
        self._thread.join(timeout)

    def _loop(self):
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._frame is not None or not self._running)
                if not self._running:
                    return
                frame, self._frame = self._frame, None
            started = time.monotonic()
            try:
                result, error = self._analyze(frame), None
            except Exception as exc:  # keep the video alive if one frame fails
                result, error = None, str(exc)
            with self._ready:
                if result is not None:
                    self._result, self._count = result, self._count + 1
                self._error = error
            time.sleep(max(0.0, self._min_interval - (time.monotonic() - started)))
