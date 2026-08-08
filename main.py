import argparse
import sys
from pathlib import Path
import cv2

from almond_detector.api import run_server
from almond_detector.config import (
    DEFAULT_CLASSIFICATION_MODEL,
    DEFAULT_DETECTION_MODEL,
    HOST,
    PORT,
)
from almond_detector.dataset import DatasetManager
from almond_detector.detector import AlmondDetector
from almond_detector.evaluator import ModelEvaluator
from almond_detector.trainer import ModelTrainer

def main():
    parser = argparse.ArgumentParser(description="Almond Detector & Classifier CLI Utility")
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # Command: train-detection
    train_det_parser = subparsers.add_parser("train-detection", help="Train YOLO detection model")
    train_det_parser.add_argument("--data", required=True, help="Path to data.yaml file")
    train_det_parser.add_argument("--epochs", type=int, default=100, help="Epochs count")
    train_det_parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    train_det_parser.add_argument("--batch", type=int, default=16, help="Batch size")
    train_det_parser.add_argument("--output-name", default="detection_best.pt", help="Output model filename")

    # Command: train-classification
    train_cls_parser = subparsers.add_parser("train-classification", help="Train YOLO classification model")
    train_cls_parser.add_argument("--data", required=True, help="Path to classification dataset folder")
    train_cls_parser.add_argument("--epochs", type=int, default=80, help="Epochs count")
    train_cls_parser.add_argument("--imgsz", type=int, default=224, help="Image size")
    train_cls_parser.add_argument("--batch", type=int, default=32, help="Batch size")
    train_cls_parser.add_argument("--output-name", default="classification_best.pt", help="Output model filename")

    # Command: predict
    predict_parser = subparsers.add_parser("predict", help="Run detection & classification on an image")
    predict_parser.add_argument("--image", required=True, help="Path to input almond image")
    predict_parser.add_argument("--detection-model", default=DEFAULT_DETECTION_MODEL, help="Detection weights path")
    predict_parser.add_argument("--classification-model", default=DEFAULT_CLASSIFICATION_MODEL, help="Classification weights path")
    predict_parser.add_argument("--save-out", default="result.jpg", help="Path to save annotated image")

    # Command: evaluate
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate model accuracy & confusion matrix")
    eval_parser.add_argument("--val-dir", required=True, help="Path to validation dataset directory")
    eval_parser.add_argument("--classification-model", default=DEFAULT_CLASSIFICATION_MODEL, help="Classification weights path")
    eval_parser.add_argument("--plot-out", default="confusion_matrix.png", help="Path to save plot")

    # Command: serve
    serve_parser = subparsers.add_parser("serve", help="Run FastAPI web server")
    serve_parser.add_argument("--host", default=HOST, help="Server host")
    serve_parser.add_argument("--port", type=int, default=PORT, help="Server port")

    # Command: verify-dataset
    verify_parser = subparsers.add_parser("verify-dataset", help="Verify dataset structure")
    verify_parser.add_argument("--path", required=True, help="Path to dataset directory")
    verify_parser.add_argument("--type", choices=["detection", "classification"], default="detection", help="Dataset type")

    args = parser.parse_args()

    if args.command == "train-detection":
        trainer = ModelTrainer(base_model="yolov8n.pt")
        trainer.train_detection(
            data_yaml=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            output_name=args.output_name
        )

    elif args.command == "train-classification":
        trainer = ModelTrainer(base_model="yolov8n-cls.pt")
        trainer.train_classification(
            dataset_dir=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            output_name=args.output_name
        )

    elif args.command == "predict":
        detector = AlmondDetector(
            detection_model_path=args.detection_model,
            classification_model_path=args.classification_model
        )
        print(f"🔍 Running inference on image: {args.image}")
        results = detector.detect_and_classify(args.image)
        
        print("\n" + "=" * 50)
        print(f"Total Almonds Detected: {results['total_almonds']}")
        print(f"Summary by Variety: {results['summary']}")
        print("=" * 50)

        for i, det in enumerate(results["detections"], 1):
            print(f"  Almond {i}: {det['type']} (conf: {det['confidence']:.2f}, det_conf: {det['detection_confidence']:.2f})")

        if args.save_out:
            annotated_img = detector.draw_results(args.image, results["detections"])
            cv2.imwrite(args.save_out, annotated_img)
            print(f"\n✓ Saved annotated result to '{args.save_out}'")

    elif args.command == "evaluate":
        evaluator = ModelEvaluator(classifier_path=args.classification_model)
        metrics = evaluator.evaluate_classification(val_dir=args.val_dir, save_plot_path=args.plot_out)
        print(f"Metrics Summary: {metrics}")

    elif args.command == "serve":
        print(f"🚀 Starting Almond Detector API server on http://{args.host}:{args.port}")
        run_server(host=args.host, port=args.port)

    elif args.command == "verify-dataset":
        if args.type == "detection":
            DatasetManager.verify_detection_dataset(args.path)
        else:
            DatasetManager.verify_classification_dataset(args.path)

    else:
        parser.print_help()

if __name__ == "__main__":
    main()
