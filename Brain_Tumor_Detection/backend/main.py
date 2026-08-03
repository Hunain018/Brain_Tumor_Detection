"""
FastAPI backend for Brain Tumor Detection (YOLOv11).

Loads the fine-tuned `best.pt` weights (trained on the Brain Tumor Detection
dataset -> classes: Astrocytoma, Glioblastoma) and exposes REST endpoints
for running inference on uploaded MRI images.
"""

import io
import os
import base64
import logging
from typing import List

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image
import numpy as np

from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("brain-tumor-api")

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
WEIGHTS_PATH = os.getenv("MODEL_WEIGHTS_PATH", os.path.join(os.path.dirname(__file__), "weights", "best.onnx"))
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.5"))
IMG_SIZE = int(os.getenv("IMG_SIZE", "640"))
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")

app = FastAPI(
    title="Brain Tumor Detection API",
    description="YOLOv11-based detection of Astrocytoma & Glioblastoma from MRI scans.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model: YOLO | None = None


@app.on_event("startup")
def load_model() -> None:
    global model
    if not os.path.exists(WEIGHTS_PATH):
        logger.error(f"Model weights not found at {WEIGHTS_PATH}. "
                     f"Place your trained best.pt there before starting the API.")
        return
    logger.info(f"Loading YOLO model from {WEIGHTS_PATH} ...")
    model = YOLO(WEIGHTS_PATH)
    logger.info(f"Model loaded. Classes: {model.names}")


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    box: List[float]  # [x1, y1, x2, y2] in pixel coordinates


class PredictionResponse(BaseModel):
    success: bool
    num_detections: int
    detections: List[Detection]
    annotated_image_base64: str
    image_width: int
    image_height: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    classes: dict


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.get("/", tags=["Health"])
def root():
    return {"message": "Brain Tumor Detection API is running. See /docs for usage."}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    return HealthResponse(
        status="ok" if model is not None else "model_not_loaded",
        model_loaded=model is not None,
        classes=model.names if model is not None else {},
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict(file: UploadFile = File(...), conf: float = CONF_THRESHOLD):
    """
    Run brain tumor detection on an uploaded MRI image.

    Returns bounding boxes/classes/confidences plus a base64-encoded
    annotated image (with boxes drawn) ready to display on the frontend.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded on the server. Check server logs.")

    if file.content_type is None or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read image: {exc}")

    width, height = image.size

    results = model.predict(source=image, conf=conf, imgsz=IMG_SIZE, verbose=False)
    result = results[0]

    detections: List[Detection] = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        detections.append(
            Detection(
                class_id=cls_id,
                class_name=model.names[cls_id],
                confidence=float(box.conf[0]),
                box=[float(v) for v in box.xyxy[0].tolist()],
            )
        )

    # result.plot() returns a BGR numpy array with boxes drawn
    annotated_bgr = result.plot()
    annotated_rgb = annotated_bgr[:, :, ::-1]
    annotated_pil = Image.fromarray(annotated_rgb)

    buffer = io.BytesIO()
    annotated_pil.save(buffer, format="PNG")
    annotated_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return PredictionResponse(
        success=True,
        num_detections=len(detections),
        detections=detections,
        annotated_image_base64=annotated_b64,
        image_width=width,
        image_height=height,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=True)
