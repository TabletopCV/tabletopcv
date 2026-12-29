# SPDX-License-Identifier: Apache-2.0
"""Optional background OpenCV capture loop for ``tabletopcv bridge`` (``--camera`` or ``--video``)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from cardvision.bridge.state import BridgeState, clamp_fps
from cardvision.infer.frames import _import_cv2


class CaptureLoop:
    """Background daemon thread pushing camera or video frames into a ``BridgeState``."""

    def __init__(
        self,
        state: BridgeState,
        *,
        camera_index: int | None = None,
        video_path: str | Path | None = None,
        loop_video: bool = False,
        fps: float = 2.0,
    ) -> None:
        if (camera_index is None) == (video_path is None):
            raise ValueError("pass exactly one of camera_index or video_path")
        if camera_index is not None and camera_index < 0:
            raise ValueError(f"camera index must be >= 0, got {camera_index}")
        if video_path is not None and not Path(video_path).is_file():
            raise FileNotFoundError(f"video file not found: {video_path}")

        self.state = state
        self.camera_index = camera_index
        self.video_path = Path(video_path) if video_path is not None else None
        self.loop_video = bool(loop_video)
        self.fps = clamp_fps(fps)
        self.source_label = (
            f"camera:{camera_index}"
            if camera_index is not None
            else f"video:{self.video_path.name}"  # type: ignore[union-attr]
        )
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error: str | None = None

    def start(self) -> None:
        """Open the capture device (checking OpenCV first) and start the background thread."""
        cv2 = _import_cv2()
        target: int | str = self.camera_index if self.camera_index is not None else str(self.video_path)
        cap = cv2.VideoCapture(target)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"cannot open capture source {self.source_label}")
        self.state.set_capture_status(source=self.source_label, running=True)
        self._thread = threading.Thread(
            target=self._run,
            args=(cv2, cap),
            name=f"tabletopcv-bridge-{self.source_label}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the capture loop to stop and wait briefly for cleanup."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        self.state.set_capture_status(running=False)

    def _run(self, cv2, cap) -> None:
        interval = 1.0 / self.fps
        start_mono = time.monotonic()
        is_video = self.video_path is not None
        video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) if is_video else 0.0
        if not (1.0 <= video_fps <= 240.0):
            video_fps = 30.0
        video_frames_per_step = max(1, int(round(video_fps * interval)))
        next_tick = start_mono
        loop_t_offset = 0.0
        frame_idx = 0

        try:
            while not self._stop_event.is_set():
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    if is_video and self.loop_video:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        loop_t_offset = max(loop_t_offset + interval, time.monotonic() - start_mono)
                        frame_idx = 0
                        ok, bgr = cap.read()
                        if not ok or bgr is None:
                            self.last_error = f"failed to loop {self.source_label}"
                            break
                    else:
                        break

                rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                t_sec = (
                    loop_t_offset + (frame_idx / video_fps)
                    if is_video
                    else max(0.0, time.monotonic() - start_mono)
                )
                self.state.process_frame(rgb, t_sec=t_sec, source=self.source_label)

                if is_video and video_frames_per_step > 1:
                    for _ in range(video_frames_per_step - 1):
                        if self._stop_event.is_set():
                            break
                        if not cap.grab():
                            break
                        frame_idx += 1
                frame_idx += 1

                next_tick += interval
                delay = next_tick - time.monotonic()
                if delay > 0.0:
                    self._stop_event.wait(delay)
                else:
                    next_tick = time.monotonic()
        except Exception as exc:
            self.last_error = str(exc)
        finally:
            cap.release()
            self.state.set_capture_status(running=False)
