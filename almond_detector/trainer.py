import os
import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Union
from ultralytics import YOLO
from almond_detector.config import RUNS_DIR, MODELS_DIR

class ModelTrainer:
    """Trainer class for YOLO detection and classification models."""

    def __init__(self, base_model: str = "yolov8n.pt"):
        self.base_model = base_model

    def train_detection(
        self,
        data_yaml: Union[str, Path],
        epochs: int = 100,
        imgsz: int = 640,
        batch: int = 16,
        patience: int = 20,
        optimizer: str = "AdamW",
        lr0: float = 0.001,
        output_name: str = "detection_best.pt",
        **kwargs: Any
    ) -> Path:
        """Train YOLO detection model on almond dataset."""
        print(f"🚀 Initializing YOLO detection training with base '{self.base_model}'...")
        model = YOLO(self.base_model)

        default_args = {
            "data": str(data_yaml),
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "patience": patience,
            "optimizer": optimizer,
            "lr0": lr0,
            "project": str(RUNS_DIR / "detect"),
            "name": "train",
            "exist_ok": True,
            "save": True,
            "augment": True,
            "mosaic": 1.0,
            "mixup": 0.5,
            "degrees": 30,
            "translate": 0.2,
            "scale": 0.7,
            "fliplr": 0.5,
            "flipud": 0.5,
        }
        default_args.update(kwargs)

        results = model.train(**default_args)
        
        # Save best model to destination
        best_path = Path(RUNS_DIR / "detect" / "train" / "weights" / "best.pt")
        dest_path = MODELS_DIR / output_name
        if best_path.exists():
            shutil.copy(best_path, dest_path)
            print(f"✅ Trained detection model saved to: {dest_path}")
            return dest_path
        else:
            print("⚠️ Detection training finished, but best.pt was not found.")
            return best_path

    def train_classification(
        self,
        dataset_dir: Union[str, Path],
        epochs: int = 80,
        imgsz: int = 224,
        batch: int = 32,
        patience: int = 15,
        optimizer: str = "AdamW",
        lr0: float = 0.0005,
        output_name: str = "classification_best.pt",
        **kwargs: Any
    ) -> Path:
        """Train YOLO classification model on almond varieties."""
        cls_base = "yolov8n-cls.pt" if self.base_model == "yolov8n.pt" else self.base_model
        print(f"🚀 Initializing YOLO classification training with base '{cls_base}'...")
        model = YOLO(cls_base)

        default_args = {
            "data": str(dataset_dir),
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "patience": patience,
            "optimizer": optimizer,
            "lr0": lr0,
            "project": str(RUNS_DIR / "classify"),
            "name": "train",
            "exist_ok": True,
            "save": True,
            "augment": True,
            "degrees": 45,
            "translate": 0.2,
            "scale": 0.6,
            "fliplr": 0.5,
            "flipud": 0.5,
            "cos_lr": True,
        }
        default_args.update(kwargs)

        results = model.train(**default_args)

        best_path = Path(RUNS_DIR / "classify" / "train" / "weights" / "best.pt")
        dest_path = MODELS_DIR / output_name
        if best_path.exists():
            shutil.copy(best_path, dest_path)
            print(f"✅ Trained classification model saved to: {dest_path}")
            return dest_path
        else:
            print("⚠️ Classification training finished, but best.pt was not found.")
            return best_path
