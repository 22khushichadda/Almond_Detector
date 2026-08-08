import os
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

class DatasetManager:
    """Utility class for dataset extraction, validation, and layout management."""

    @staticmethod
    def extract_zip(zip_path: Union[str, Path], extract_to: Union[str, Path]) -> Path:
        """Extract a dataset zip file to target directory."""
        zip_path = Path(zip_path)
        extract_to = Path(extract_to)
        
        if not zip_path.exists():
            raise FileNotFoundError(f"Zip file not found at {zip_path}")
        
        extract_to.mkdir(parents=True, exist_ok=True)
        print(f"Extracting '{zip_path.name}' -> '{extract_to}'...")
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
            
        print("✓ Extraction complete.")
        return extract_to

    @staticmethod
    def verify_detection_dataset(dataset_dir: Union[str, Path]) -> Dict[str, Union[bool, int, str]]:
        """Verify object detection dataset layout (train/valid/test & data.yaml)."""
        dataset_dir = Path(dataset_dir)
        info = {
            "valid": True,
            "train_images": 0,
            "val_images": 0,
            "data_yaml": None,
            "errors": []
        }
        
        yaml_candidates = list(dataset_dir.glob("**/data.yaml"))
        if yaml_candidates:
            info["data_yaml"] = str(yaml_candidates[0])
        else:
            info["valid"] = False
            info["errors"].append("Missing data.yaml")

        for split in ["train", "valid", "val"]:
            split_dir = dataset_dir / split
            if not split_dir.exists():
                split_candidates = list(dataset_dir.glob(f"**/{split}"))
                if split_candidates:
                    split_dir = split_candidates[0]
            
            if split_dir.exists():
                images = [f for f in split_dir.rglob("*") if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]]
                if "train" in split:
                    info["train_images"] = len(images)
                else:
                    info["val_images"] += len(images)

        print(f"Detection Dataset Verification for '{dataset_dir}':")
        print(f"  - data.yaml: {info['data_yaml']}")
        print(f"  - Train images: {info['train_images']}")
        print(f"  - Val images: {info['val_images']}")
        return info

    @staticmethod
    def create_data_yaml(
        dataset_dir: Union[str, Path],
        train_rel: str = "train",
        val_rel: str = "valid",
        test_rel: Optional[str] = "test",
        nc: int = 1,
        names: Optional[List[str]] = None
    ) -> Path:
        """Create standard data.yaml for YOLO detection training."""
        dataset_dir = Path(dataset_dir).resolve()
        yaml_path = dataset_dir / "data.yaml"
        if names is None:
            names = ["almond"]

        content = f"""path: {dataset_dir.as_posix()}
train: {train_rel}
val: {val_rel}
"""
        if test_rel:
            content += f"test: {test_rel}\n"
        
        content += f"\nnc: {nc}\nnames: {names}\n"

        yaml_path.write_text(content, encoding="utf-8")
        print(f"✓ Created data.yaml at {yaml_path}")
        return yaml_path

    @staticmethod
    def verify_classification_dataset(dataset_dir: Union[str, Path]) -> Dict[str, Union[bool, List[str], Dict[str, int]]]:
        """Verify image classification dataset layout (class folders under train/val)."""
        dataset_dir = Path(dataset_dir)
        info = {
            "valid": True,
            "classes": [],
            "class_counts": {},
            "errors": []
        }

        train_dir = dataset_dir / "train"
        if not train_dir.exists():
            candidates = list(dataset_dir.glob("**/train"))
            if candidates:
                train_dir = candidates[0]

        if not train_dir.exists():
            info["valid"] = False
            info["errors"].append("Could not find 'train' split directory.")
            return info

        class_dirs = [d for d in train_dir.iterdir() if d.is_dir()]
        info["classes"] = [d.name for d in class_dirs]

        for class_dir in class_dirs:
            images = [f for f in class_dir.glob("*") if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]]
            info["class_counts"][class_dir.name] = len(images)

        print(f"Classification Dataset Verification for '{dataset_dir}':")
        print(f"  - Classes found ({len(info['classes'])}): {info['classes']}")
        for c, count in info["class_counts"].items():
            print(f"    * {c}: {count} images")

        return info
