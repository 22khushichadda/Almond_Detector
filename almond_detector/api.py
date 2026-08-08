import io
import os
from typing import Any, Dict, Optional
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

from almond_detector.config import (
    DEFAULT_CLASSIFICATION_MODEL,
    DEFAULT_DETECTION_MODEL,
    HOST,
    PORT,
)
from almond_detector.detector import AlmondDetector

app = FastAPI(
    title="Almond Detector & Classifier API",
    description="Production API for detecting almonds and classifying varieties (Mamra, Regular, Sanora, Carmel, Polish)",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global detector instance
detector_instance: Optional[AlmondDetector] = None

def get_detector() -> AlmondDetector:
    """Lazy initialize global AlmondDetector singleton."""
    global detector_instance
    if detector_instance is None:
        detection_model = os.getenv("DETECTION_MODEL_PATH", DEFAULT_DETECTION_MODEL)
        classification_model = os.getenv("CLASSIFICATION_MODEL_PATH", DEFAULT_CLASSIFICATION_MODEL)
        
        detector_instance = AlmondDetector()
        
        if os.path.exists(detection_model):
            detector_instance.load_detection_model(detection_model)
        else:
            print(f"⚠️ Warning: Detection model weight not found at '{detection_model}'. Upload models to start inference.")

        if os.path.exists(classification_model):
            detector_instance.load_classification_model(classification_model)
        else:
            print(f"⚠️ Warning: Classification model weight not found at '{classification_model}'.")
            
    return detector_instance

@app.get("/", tags=["Health"])
async def root() -> Dict[str, str]:
    return {"message": "Almond Detector API is running"}

@app.get("/health", tags=["Health"])
async def health() -> Dict[str, str]:
    detector = get_detector()
    det_status = "loaded" if detector.detector else "unloaded"
    cls_status = "loaded" if detector.classifier else "unloaded"
    return {
        "status": "healthy",
        "detection_model": det_status,
        "classification_model": cls_status
    }

@app.post("/predict", tags=["Inference"])
async def predict(
    image: UploadFile = File(...),
    detection_conf: float = 0.3,
    classification_conf: float = 0.6
) -> Dict[str, Any]:
    """Upload an image to detect almonds and classify their varieties."""
    if not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File provided is not a valid image format."
        )

    try:
        image_bytes = await image.read()
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        detector = get_detector()
        if detector.detector is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Detection model weights are not loaded."
            )

        results = detector.detect_and_classify(
            image=pil_image,
            detection_conf=detection_conf,
            classification_conf=classification_conf
        )
        return results

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(e)}"
        )

def run_server(host: str = HOST, port: int = PORT) -> None:
    """Start uvicorn server for FastAPI application."""
    import uvicorn
    uvicorn.run(app, host=host, port=port)
