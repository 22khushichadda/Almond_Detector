import os
from pathlib import Path
from typing import Dict, List, Optional, Union
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix
from ultralytics import YOLO

from almond_detector.config import ALMOND_CLASSES

class ModelEvaluator:
    """Evaluator for classification models and almond detection metrics."""

    def __init__(self, classifier_path: Union[str, Path]):
        self.classifier_path = Path(classifier_path)
        if not self.classifier_path.exists():
            raise FileNotFoundError(f"Classifier model not found at {classifier_path}")
        self.classifier = YOLO(str(self.classifier_path))

    def evaluate_classification(
        self,
        val_dir: Union[str, Path],
        class_names: Optional[List[str]] = None,
        save_plot_path: Optional[Union[str, Path]] = "confusion_matrix.png"
    ) -> Dict[str, float]:
        """
        Evaluate classification model on a validation dataset folder.
        Generates confusion matrix plot and computes per-class & overall accuracy.
        """
        val_dir = Path(val_dir)
        if class_names is None:
            class_names = ALMOND_CLASSES

        true_labels = []
        pred_labels = []

        print(f"🔍 Running validation evaluation on '{val_dir}'...")

        for class_idx, class_name in enumerate(class_names):
            class_path = val_dir / class_name
            if not class_path.exists():
                continue

            images = [f for f in class_path.glob("*") if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]]
            print(f"   Evaluating {class_name}: {len(images)} images")

            for img_file in images:
                results = self.classifier(str(img_file), verbose=False)
                probs = results[0].probs.data.cpu().numpy()
                pred_idx = int(np.argmax(probs))

                true_labels.append(class_idx)
                pred_labels.append(pred_idx)

        if not true_labels:
            print("❌ No evaluation images found in specified validation directory.")
            return {}

        accuracy = float(np.sum(np.array(true_labels) == np.array(pred_labels)) / len(true_labels))
        print(f"\n📊 Overall Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

        # Per-class accuracy
        per_class_acc = {}
        for i, name in enumerate(class_names):
            mask = np.array(true_labels) == i
            if np.sum(mask) > 0:
                acc = float(np.sum(np.array(pred_labels)[mask] == i) / np.sum(mask))
                per_class_acc[name] = round(acc, 4)
                print(f"   {name}: {acc * 100:.1f}%")

        # Compute Confusion Matrix
        cm = confusion_matrix(true_labels, pred_labels)
        
        plt.figure(figsize=(9, 7))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            annot_kws={"size": 12}
        )
        plt.xlabel("Predicted Label", fontsize=12)
        plt.ylabel("True Label", fontsize=12)
        plt.title(f"Confusion Matrix - Almond Classification\nOverall Accuracy: {accuracy * 100:.2f}%", fontsize=13)
        plt.tight_layout()

        if save_plot_path:
            plt.savefig(str(save_plot_path), dpi=150, bbox_inches="tight")
            print(f"✅ Confusion matrix plot saved to '{save_plot_path}'")
        
        plt.close()

        return {
            "overall_accuracy": round(accuracy, 4),
            "per_class_accuracy": per_class_acc
        }
