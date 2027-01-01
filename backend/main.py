"""Backend: receives a road photo, runs the model, sends back the results."""
import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

from backend.detector import process_frame

ROOT = Path(__file__).resolve().parent.parent
model = YOLO(str(ROOT / "models" / "best.pt"))  # load once when the server starts

app = FastAPI(title="Road Health Monitor")


def to_data_url(image):
    """Turn an image into text so it can travel inside the JSON reply."""
    ok, buffer = cv2.imencode(".jpg", image)
    if not ok:
        raise HTTPException(500, "Could not encode the image.")
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode()


@app.post("/api/detect")
def detect(
    file: UploadFile = File(...),
    confidence: float = Form(0.25, ge=0.1, le=0.9),
    normalize: bool = Form(True),
):
    data = np.frombuffer(file.file.read(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise HTTPException(400, "That file is not a readable image.")

    cleaned, marked, count, damage, severity, _ = process_frame(
        image, model, confidence, normalize
    )
    return {
        "potholes": count,
        "damage_percent": round(float(damage), 2),
        "severity": severity,
        "normalized_image": to_data_url(cleaned),
        "result_image": to_data_url(marked),
    }


# Serve the web page. Keep this last so /api/detect is matched first.
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
