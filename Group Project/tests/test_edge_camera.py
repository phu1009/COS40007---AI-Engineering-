"""Camera-layer tests with MockSource (no camera, no OpenCV): slow start-up, stuck camera,
unplugged camera and re-open, clean shutdown."""

import time

import pytest

from src.edge.camera import CameraError, CameraPolicy, LatestFrameReader, MockSource


def test_slow_first_frame_is_waited_for():
    reader = LatestFrameReader(MockSource(first_delay_s=0.4), timeout_s=0.1, startup_timeout_s=2.0).open()
    try:
        frame, _ = reader.read()
        assert frame.shape == (480, 640, 3)
        reader.read()  # later frames arrive within the normal timeout
    finally:
        reader.close()


def test_camera_that_never_delivers_times_out():
    reader = LatestFrameReader(MockSource(first_delay_s=5), timeout_s=0.1, startup_timeout_s=0.3).open()
    t = time.monotonic()
    with pytest.raises(CameraError, match="timeout"):
        reader.read()
    assert time.monotonic() - t < 2
    reader.close(wait_s=0.1)


def test_unplugged_camera_raises_and_can_be_reopened():
    mock = MockSource(fail_after=3)
    reader = LatestFrameReader(mock, timeout_s=1.0).open()
    with pytest.raises(CameraError, match="disconnected"):
        for _ in range(10):
            reader.read()
    assert reader.failed
    reader.close()
    reader.open()  # what the app does every 3 s while the camera is gone
    assert not reader.failed
    reader.read()
    reader.close()


def test_close_stops_the_thread_and_releases_the_camera():
    mock = MockSource()
    reader = LatestFrameReader(mock).open()
    reader.read()
    thread = reader.thread
    reader.close()
    assert not thread.is_alive()
    assert mock.opened is False


def test_camera_view_runs_while_watched_and_stops_after_idle_time():
    now = [0.0]
    p = CameraPolicy(view=True, idle_off_s=30, clock=lambda: now[0])
    assert not p.wanted(0, False)          # nobody watching: camera stays off
    assert p.wanted(1, False)              # page open: live view
    now[0] = 20
    assert p.wanted(0, False)              # viewer left 20 s ago (page reload): still on
    now[0] = 51
    assert not p.wanted(0, False)          # 31 s without viewers: off
    assert p.wanted(0, True)               # a check always needs the camera


def test_privacy_mode_runs_the_camera_only_during_a_check():
    p = CameraPolicy(view=False, idle_off_s=30, clock=lambda: 0.0)
    assert not p.wanted(3, False)
    assert p.wanted(0, True) and not p.wanted(1, False)
