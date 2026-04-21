from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import numpy as np
import cv2
import base64
import json
import csv
import os
from datetime import datetime
from typing import Optional
from fer import FER

app = FastAPI(title="Mood Detector API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files (frontend)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Initialize FER detector
detector = FER(mtcnn=False)

# History file
HISTORY_FILE = "mood_history.csv"

# Ensure history file exists with headers
if not os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "dominant_emotion", "angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"])


class PredictBase64(BaseModel):
    image: str  # base64 encoded


def decode_image(data: str) -> np.ndarray:
    """Decode base64 image to numpy array."""
    if "," in data:
        data = data.split(",")[1]
    img_bytes = base64.b64decode(data)
    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img


def run_detection(img: np.ndarray) -> dict:
    """Run FER detection and return structured result."""
    result = detector.detect_emotions(img)

    if not result:
        return {"error": "No face detected", "emotions": {}, "dominant": None, "confidence": 0}

    emotions = result[0]["emotions"]
    dominant = max(emotions, key=emotions.get)
    confidence = round(float(emotions[dominant]) * 100, 1)
    # Convert all values to plain Python floats (FER may return numpy floats)
    emotions_pct = {k: round(float(v) * 100, 1) for k, v in emotions.items()}
    # Convert box to plain list of ints (FER returns numpy array)
    box = [int(x) for x in result[0]["box"]]

    return {
        "dominant": dominant,
        "confidence": confidence,
        "emotions": emotions_pct,
        "box": box,
        "error": None
    }


def save_to_history(result: dict):
    """Append a prediction result to the CSV history file."""
    if result.get("error") or not result.get("dominant"):
        return
    e = result["emotions"]
    row = [
        datetime.now().isoformat(timespec="seconds"),
        result["dominant"],
        e.get("angry", 0),
        e.get("disgust", 0),
        e.get("fear", 0),
        e.get("happy", 0),
        e.get("sad", 0),
        e.get("surprise", 0),
        e.get("neutral", 0),
    ]
    with open(HISTORY_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)


@app.get("/")
def root():
    return FileResponse("static/index.html")


@app.post("/predict/upload")
async def predict_upload(file: UploadFile = File(...)):
    """Predict mood from uploaded image file."""
    contents = await file.read()
    arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
    result = run_detection(img)
    save_to_history(result)
    return result


@app.post("/predict/base64")
async def predict_base64(payload: PredictBase64):
    """Predict mood from base64-encoded image (webcam frame)."""
    try:
        img = decode_image(payload.image)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image decode error: {e}")
    result = run_detection(img)
    save_to_history(result)
    return result


@app.get("/history")
def get_history(limit: int = 50):
    """Return recent prediction history."""
    rows = []
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    return {"history": rows[-limit:]}


@app.delete("/history")
def clear_history():
    """Clear all prediction history."""
    with open(HISTORY_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "dominant_emotion", "angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"])
    return {"message": "History cleared"}


@app.get("/history/download")
def download_history():
    """Download history CSV file."""
    if not os.path.exists(HISTORY_FILE):
        raise HTTPException(status_code=404, detail="No history file found")
    return FileResponse(
        HISTORY_FILE,
        media_type="text/csv",
        filename=f"mood_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
