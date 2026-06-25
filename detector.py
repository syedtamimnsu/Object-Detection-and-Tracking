"""
detector.py
-----------
YOLOv8 object detection wrapper.
Loads the model once and exposes a clean detect() interface that returns
raw bounding-box results ready for the DeepSORT tracker.
"""

from ultralytics import YOLO
import numpy as np


class ObjectDetector:
    """Wraps YOLOv8 inference and converts results to DeepSORT-compatible format."""

    def __init__(self, model_name: str = "yolov8n.pt", confidence: float = 0.4):
        """
        Args:
            model_name:  YOLOv8 model variant.
                         'yolov8n.pt' (nano) is fastest; swap for 'yolov8s.pt',
                         'yolov8m.pt', etc. for higher accuracy at lower speed.
            confidence:  Minimum detection confidence (0–1). Detections below
                         this threshold are discarded.
        """
        print(f"[Detector] Loading YOLOv8 model: {model_name} ...")
        self.model = YOLO(model_name)
        self.confidence = confidence
        # COCO class names bundled with the model
        self.class_names = self.model.names
        print(f"[Detector] Model loaded. {len(self.class_names)} classes available.")

    def detect(self, frame: np.ndarray) -> list[tuple]:
        """
        Run inference on a single BGR frame and return detections.

        Args:
            frame: BGR image as a NumPy array (H, W, 3).

        Returns:
            List of tuples: ([x1, y1, x2, y2], confidence, class_name)
            This is exactly what deep-sort-realtime expects.
        """
        results = self.model(frame, verbose=False)[0]  # single-frame inference
        detections = []

        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < self.confidence:
                continue  # skip low-confidence predictions

            # Bounding box in pixel coordinates [x1, y1, x2, y2]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cls_id = int(box.cls[0])
            cls_name = self.class_names.get(cls_id, f"class_{cls_id}")

            # DeepSORT expects ([left, top, right, bottom], confidence, class_name)
            detections.append(([x1, y1, x2, y2], conf, cls_name))

        return detections
