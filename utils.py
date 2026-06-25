"""
utils.py
--------
Shared helper functions:
  - Drawing bounding boxes with labels on frames
  - FPS computation and overlay
  - A colour palette so each track ID gets a consistent colour
"""

import time
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Colour palette — 20 visually distinct BGR colours cycling by track_id
# ---------------------------------------------------------------------------
_PALETTE = [
    (230,  25,  75), (  60, 180,  75), (255, 225,  25), (  0, 130, 200),
    (245, 130,  48), (145,  30, 180), ( 70, 240, 240), (240,  50, 230),
    (210, 245,  60), (250, 190, 212), (  0, 128, 128), (220, 190, 255),
    (170, 110,  40), (255, 250, 200), (128,   0,   0), (170, 255, 195),
    (128, 128,   0), (255, 215, 180), (  0,   0, 128), (128, 128, 128),
]

def _colour_for(track_id: int) -> tuple[int, int, int]:
    """Return a stable BGR colour for a given track ID."""
    return _PALETTE[int(track_id) % len(_PALETTE)]



# ---------------------------------------------------------------------------
# Bounding-box drawing
# ---------------------------------------------------------------------------
def draw_tracks(frame: np.ndarray, tracks) -> np.ndarray:
    """
    Draw bounding boxes and labels for all confirmed tracks.

    Each box is coloured by track_id so the same object keeps the same
    colour across frames.  The label format is:
        #<track_id>  <class_name>

    Args:
        frame:  BGR image to draw on (modified in-place).
        tracks: List of confirmed DeepSORT Track objects.

    Returns:
        The annotated frame (same object that was passed in).
    """
    for track in tracks:
        track_id = track.track_id
        cls_name = track.get_det_class() or "unknown"
        colour = _colour_for(track_id)

        # Bounding box coordinates
        x1, y1, x2, y2 = map(int, track.to_tlbr())

        # Draw rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness=2)

        # Build label text
        label = f"#{track_id}  {cls_name}"

        # Compute label background size so text is always readable
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.6, thickness=1
        )
        label_top = max(y1 - text_h - baseline - 4, 0)

        # Filled rectangle behind the text
        cv2.rectangle(
            frame,
            (x1, label_top),
            (x1 + text_w + 4, label_top + text_h + baseline + 4),
            colour,
            thickness=-1,   # filled
        )

        # White text on the filled background
        cv2.putText(
            frame,
            label,
            (x1 + 2, label_top + text_h + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.6,
            color=(255, 255, 255),
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    return frame


# ---------------------------------------------------------------------------
# FPS counter
# ---------------------------------------------------------------------------
class FPSCounter:
    """Rolling average FPS counter using a fixed window of recent frame times."""

    def __init__(self, window: int = 30):
        """
        Args:
            window: Number of recent frame durations to average over.
                    Larger window = smoother number; smaller = more reactive.
        """
        self._window = window
        self._times: list[float] = []
        self._last = time.perf_counter()

    def tick(self) -> float:
        """
        Record that a new frame has been processed.

        Returns:
            Current rolling-average FPS as a float.
        """
        now = time.perf_counter()
        self._times.append(now - self._last)
        self._last = now

        # Keep only the most recent `window` samples
        if len(self._times) > self._window:
            self._times.pop(0)

        avg_duration = sum(self._times) / len(self._times)
        return 1.0 / avg_duration if avg_duration > 0 else 0.0

    def draw(self, frame: np.ndarray, fps: float) -> np.ndarray:
        """
        Overlay the FPS value in the top-left corner of the frame.

        Args:
            frame: BGR image to annotate (modified in-place).
            fps:   FPS value to display.

        Returns:
            Annotated frame.
        """
        text = f"FPS: {fps:.1f}"
        cv2.putText(
            frame,
            text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.9,
            color=(0, 255, 0),      # bright green — easy to read on any background
            thickness=2,
            lineType=cv2.LINE_AA,
        )
        return frame


# ---------------------------------------------------------------------------
# Video source helper
# ---------------------------------------------------------------------------
def open_video_source(source) -> cv2.VideoCapture:
    """
    Open a webcam or a video file via OpenCV.

    Args:
        source: 0 (or any int) for the default webcam, or a string path to a
                video file.

    Returns:
        An opened cv2.VideoCapture object.

    Raises:
        RuntimeError: If the source cannot be opened.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        kind = "webcam" if isinstance(source, int) else f"file '{source}'"
        raise RuntimeError(
            f"[Error] Could not open {kind}. "
            "Check that the camera is connected or the file path is correct."
        )
    return cap
