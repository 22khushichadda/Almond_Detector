import os
import cv2
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from PIL import Image
from ultralytics import YOLO

from almond_detector.config import (
    ALMOND_CLASSES,
    CLASS_COLOR_MAP,
    DEFAULT_CLASSIFICATION_CONF,
    DEFAULT_DETECTION_CONF,
    DEFAULT_IOU_THRESH,
)

class AlmondDetector:
    """End-to-end Almond Detection & Classification Pipeline."""

    def __init__(
        self,
        detection_model_path: Optional[Union[str, Path]] = None,
        classification_model_path: Optional[Union[str, Path]] = None
    ):
        self.detector = None
        self.classifier = None

        if detection_model_path and Path(detection_model_path).exists():
            self.load_detection_model(detection_model_path)
        
        if classification_model_path and Path(classification_model_path).exists():
            self.load_classification_model(classification_model_path)

    def load_detection_model(self, path: Union[str, Path]) -> None:
        """Load YOLO object detection model weights."""
        print(f"📂 Loading detection model from '{path}'...")
        self.detector = YOLO(str(path))
        print("✅ Detection model loaded.")

    def load_classification_model(self, path: Union[str, Path]) -> None:
        """Load YOLO classification model weights."""
        print(f"📂 Loading classification model from '{path}'...")
        self.classifier = YOLO(str(path))
        print("✅ Classification model loaded.")

    def _preprocess_image(self, input_image: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
        """Convert input image into standard BGR numpy array format."""
        if isinstance(input_image, (str, Path)):
            img = cv2.imread(str(input_image))
            if img is None:
                raise ValueError(f"Could not load image from {input_image}")
            return img
        elif isinstance(input_image, Image.Image):
            return cv2.cvtColor(np.array(input_image), cv2.COLOR_RGB2BGR)
        elif isinstance(input_image, np.ndarray):
            return input_image.copy()
        else:
            raise TypeError(f"Unsupported image type: {type(input_image)}")

    def _enhance_crop(self, crop: np.ndarray) -> np.ndarray:
        """Apply slight sharpening and contrast adjustment to cropped almond image."""
        kernel = np.array([[-0.5, -0.5, -0.5],
                           [-0.5,  5.0, -0.5],
                           [-0.5, -0.5, -0.5]])
        sharpened = cv2.filter2D(crop, -1, kernel)
        enhanced = cv2.convertScaleAbs(sharpened, alpha=1.1, beta=5)
        return enhanced

    def _classify_crop(self, crop: np.ndarray, tta: bool = True) -> Tuple[str, float]:
        """Classify cropped almond image with optional Test-Time Augmentation (TTA)."""
        if self.classifier is None:
            return ("almond", 1.0)

        crop_resized = cv2.resize(crop, (224, 224))
        orientations = [crop_resized]

        if tta:
            orientations.append(cv2.rotate(crop_resized, cv2.ROTATE_90_CLOCKWISE))
            orientations.append(cv2.rotate(crop_resized, cv2.ROTATE_90_COUNTERCLOCKWISE))

        class_scores: Dict[str, List[float]] = {}

        for img in orientations:
            res = self.classifier(img, verbose=False)[0]
            probs = res.probs.data.cpu().numpy()
            top_idx = int(np.argmax(probs))
            
            if hasattr(res, 'names') and top_idx in res.names:
                cls_name = res.names[top_idx]
            elif top_idx < len(ALMOND_CLASSES):
                cls_name = ALMOND_CLASSES[top_idx]
            else:
                cls_name = f"class_{top_idx}"

            conf = float(probs[top_idx])
            class_scores.setdefault(cls_name, []).append(conf)

        # Pick class with highest average confidence across orientations
        best_class = max(class_scores.keys(), key=lambda k: sum(class_scores[k]) / len(class_scores[k]))
        best_conf = sum(class_scores[best_class]) / len(class_scores[best_class])
        return (best_class, float(best_conf))

    def detect_and_classify(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        detection_conf: float = DEFAULT_DETECTION_CONF,
        classification_conf: float = DEFAULT_CLASSIFICATION_CONF,
        iou_thresh: float = DEFAULT_IOU_THRESH,
        max_det: int = 50,
        tta: bool = True
    ) -> Dict[str, Any]:
        """
        Run full end-to-end detection and classification on an almond image.
        
        Returns:
            Dict with total_almonds, detections, summary, mode, and image_size.
        """
        img = self._preprocess_image(image)
        h, w = img.shape[:2]

        if self.detector is None:
            raise RuntimeError("Detection model is not loaded. Call load_detection_model() first.")

        # Run detector
        results = self.detector(img, conf=detection_conf, iou=iou_thresh, max_det=max_det, verbose=False)[0]

        detections = []
        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            det_confs = results.boxes.conf.cpu().numpy()

            for box, det_conf in zip(boxes, det_confs):
                x1, y1, x2, y2 = map(int, box)

                # Adaptive padding
                box_w, box_h = x2 - x1, y2 - y1
                pad = int(min(box_w, box_h) * 0.1)

                px1 = max(0, x1 - pad)
                py1 = max(0, y1 - pad)
                px2 = min(w, x2 + pad)
                py2 = min(h, y2 + pad)

                crop = img[py1:py2, px1:px2]
                if crop.size == 0:
                    continue

                crop_enhanced = self._enhance_crop(crop)
                cls_name, cls_conf = self._classify_crop(crop_enhanced, tta=tta)

                if cls_conf >= classification_conf:
                    detections.append({
                        "box": [x1, y1, x2, y2],
                        "type": cls_name,
                        "confidence": round(cls_conf, 4),
                        "detection_confidence": round(float(det_conf), 4),
                    })

        # Calculate summary count per variety
        summary = {}
        for d in detections:
            almond_type = d["type"]
            summary[almond_type] = summary.get(almond_type, 0) + 1

        mode = "high_accuracy" if len(detections) <= 2 else "standard"

        return {
            "total_almonds": len(detections),
            "detections": detections,
            "summary": summary,
            "mode": mode,
            "image_size": {"width": w, "height": h}
        }

    def draw_results(self, image: Union[str, Path, np.ndarray, Image.Image], detections: List[Dict[str, Any]]) -> np.ndarray:
        """Draw bounding boxes, labels, and confidence metrics on an image."""
        img = self._preprocess_image(image)
        annotated = img.copy()

        for det in detections:
            x1, y1, x2, y2 = det["box"]
            cls_name = det["type"]
            conf = det["confidence"]

            color = CLASS_COLOR_MAP.get(cls_name, (0, 255, 0))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label = f"{cls_name} {conf:.2f}"
            (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            
            # Fill background box for text
            cv2.rectangle(annotated, (x1, y1 - label_h - 6), (x1 + label_w + 4, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        return annotated
