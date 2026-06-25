"""
tracker.py
----------
DeepSORT multi-object tracking wrapper.
Accepts raw YOLO detections and returns confirmed tracks with stable IDs
that persist across frames even through brief occlusions.
"""

from deep_sort_realtime.deepsort_tracker import DeepSort


class ObjectTracker:
    """Thin wrapper around DeepSort to expose a clean update() interface."""

    def __init__(
        self,
        max_age: int = 30,
        n_init: int = 3,
        nn_budget: int = 100,
        embedder: str = "mobilenet",
    ):
        """
        Args:
            max_age:   Number of frames a lost track is kept alive before deletion.
                       Higher = tracks survive longer occlusions, but may drift.
            n_init:    Frames a new detection must be seen consecutively before
                       its track ID is confirmed and displayed.
            nn_budget: Maximum appearance-descriptor history per track.
            embedder:  Re-ID feature extractor. 'mobilenet' is fast and reliable;
                       'clip_RN50' gives better accuracy at the cost of speed.
        """
        print(f"[Tracker] Initialising DeepSORT (embedder={embedder}) ...")
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            nn_budget=nn_budget,
            embedder=embedder,
            half=True,          # FP16 inference where available — speeds up GPU
            bgr=True,           # frames are OpenCV BGR (not RGB)
        )
        print("[Tracker] DeepSORT ready.")

    def update(self, detections: list[tuple], frame):
        """
        Feed new detections into the tracker and get confirmed tracks back.

        Args:
            detections: List of ([x1,y1,x2,y2], confidence, class_name) tuples
                        (output of ObjectDetector.detect).
            frame:      The current BGR frame — DeepSORT uses it to extract
                        appearance embeddings for re-identification.

        Returns:
            List of active Track objects. Each track exposes:
              - track.track_id          → unique integer ID
              - track.to_tlbr()         → [x1, y1, x2, y2] bounding box
              - track.get_det_class()   → class name string
              - track.is_confirmed()    → True once seen n_init times
        """
        # DeepSORT returns a list of Track objects; filter to confirmed only
        tracks = self.tracker.update_tracks(detections, frame=frame)
        return [t for t in tracks if t.is_confirmed()]
