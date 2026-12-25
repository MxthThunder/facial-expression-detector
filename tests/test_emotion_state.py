import threading
import time

from emotion_state import EMOTIONS, BackgroundAnalyzer, EmotionSmoother


def wait_until(check, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.005)
    return False


def test_label_changes_only_after_enough_steady_readings():
    s = EmotionSmoother(hold=4)
    assert [s.update({"happy": 100}) for _ in range(4)] == ["neutral"] * 3 + ["happy"]


def test_one_odd_reading_does_not_flip_the_label():
    s = EmotionSmoother(hold=4)
    for _ in range(6):
        s.update({"happy": 100})
    assert s.update({"angry": 100}) == "happy"


def test_close_scores_keep_the_old_label():
    s = EmotionSmoother(margin=8, hold=2)
    for _ in range(10):
        s.update({"sad": 51, "fear": 49})
    assert s.label == "neutral"


def test_percentages_cover_all_emotions_and_add_up():
    s = EmotionSmoother()
    assert sum(s.percentages().values()) == 0
    s.update({"happy": 30, "sad": 10})
    assert set(s.percentages()) == set(EMOTIONS)
    assert abs(sum(s.percentages().values()) - 100) < 1e-9


def test_video_loop_never_waits_and_old_frames_are_skipped():
    gate, seen = threading.Event(), []

    def slow(frame):
        seen.append(frame)
        gate.wait(3)
        return frame

    a = BackgroundAnalyzer(slow)
    a.submit(0)
    assert wait_until(lambda: seen == [0])
    started = time.monotonic()
    for i in range(1, 101):
        a.submit(i)
    assert time.monotonic() - started < 0.5  # the model is still blocked here
    gate.set()
    assert wait_until(lambda: a.latest()[0] == 2)
    assert seen == [0, 100]
    a.stop()


def test_a_failed_frame_does_not_stop_the_thread():
    def flaky(frame):
        if frame == "bad":
            raise ValueError("no face")
        return frame

    a = BackgroundAnalyzer(flaky)
    a.submit("bad")
    assert wait_until(lambda: a.latest()[2] == "no face")
    a.submit("good")
    assert wait_until(lambda: a.latest() == (1, "good", None))
    a.stop()
    assert not a._thread.is_alive()
