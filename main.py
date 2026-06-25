"""
main.py
-------
Entry point for the Real-Time Object Detection & Tracking pipeline.

Usage
-----
Webcam mode (default):
    python main.py

Video file mode:
    python main.py --source path/to/video.mp4

Optional flags:
    --model      YOLOv8 variant to use (default: yolov8n.pt)
    --conf       Detection confidence threshold (default: 0.4)
    --max-age    DeepSORT max frames before a lost track is dropped (default: 30)
"""

import argparse
import sys

import cv2

from detector import ObjectDetector
from tracker import ObjectTracker
from utils import FPSCounter, draw_tracks, open_video_source


def parse_args() -> argparse.Namespace:
    """Define and parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Real-Time Object Detection & Tracking — YOLOv8 + DeepSORT"
    )
    parser.add_argument(
        "--source",
        default=0,
        help=(
            "Video source. "
            "0 (default) = webcam; "
            "or a path to a video file, e.g. --source video.mp4"
        ),
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLOv8 model weights. Options: yolov8n/s/m/l/x.pt (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Minimum detection confidence threshold, 0–1 (default: 0.4)",
    )
    parser.add_argument(
        "--max-age",
        type=int,
        default=30,
        help="DeepSORT max frames a lost track is kept alive (default: 30)",
    )
    args = parser.parse_args()

    # Convert --source to int if it looks like a camera index
    if str(args.source).isdigit():
        args.source = int(args.source)

    return args


def run(args: argparse.Namespace) -> None:
    """
    Main pipeline loop.

    1. Open video source (webcam or file).
    2. Initialise YOLOv8 detector and DeepSORT tracker.
    3. Per frame: detect → track → annotate → display.
    4. Exit cleanly on 'Q' press or end-of-video.
    """
    # ------------------------------------------------------------------ #
    # 1. Open video source
    # ------------------------------------------------------------------ #
    try:
        cap = open_video_source(args.source)
    except RuntimeError as exc:
        print(exc)
        sys.exit(1)

    source_label = "Webcam" if isinstance(args.source, int) else args.source
    print(f"[Main] Video source opened: {source_label}")

    # ------------------------------------------------------------------ #
    # 2. Initialise detector and tracker
    # ------------------------------------------------------------------ #
    detector = ObjectDetector(model_name=args.model, confidence=args.conf)
    tracker  = ObjectTracker(max_age=args.max_age)
    fps_counter = FPSCounter(window=30)

    print("[Main] Starting detection loop. Press 'Q' to quit.\n")

    # ------------------------------------------------------------------ #
    # 3. Frame loop
    # ------------------------------------------------------------------ #
    while True:
        ret, frame = cap.read()

        # End of video file or camera disconnected
        if not ret:
            if isinstance(args.source, int):
                print("[Main] Camera frame read failed. Is the webcam connected?")
            else:
                print("[Main] End of video file reached.")
            break

        # --- Detection: run YOLOv8 on the current frame -----------------
        detections = detector.detect(frame)

        # --- Tracking: update DeepSORT with new detections ---------------
        tracks = tracker.update(detections, frame)

        # --- Annotation: draw boxes + labels + FPS on the frame ---------
        frame = draw_tracks(frame, tracks)
        fps   = fps_counter.tick()
        frame = fps_counter.draw(frame, fps)

        # Track count overlay (bottom-left)
        cv2.putText(
            frame,
            f"Tracks: {len(tracks)}",
            (10, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.7,
            color=(0, 200, 255),
            thickness=2,
            lineType=cv2.LINE_AA,
        )

        # --- Display -------------------------------------------------------
        cv2.imshow("Object Detection & Tracking — Press Q to quit", frame)

        # Quit on 'Q' (works for both lower and upper case)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            print("[Main] Quit signal received.")
            break

    # ------------------------------------------------------------------ #
    # 4. Clean up
    # ------------------------------------------------------------------ #
    cap.release()
    cv2.destroyAllWindows()
    print("[Main] Resources released. Goodbye!")


if __name__ == "__main__":
    args = parse_args()
    run(args)
