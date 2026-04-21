# MoodScan — Facial Emotion Detector

A full-stack mood detection app using the FER library, FastAPI, and a dark-mode HTML/CSS/JS frontend.

## Features
- 📷 Live webcam analysis (with optional auto-mode every 3s)
- 🖼️ Image upload (drag & drop or browse)
- 📊 Confidence bars for all 7 emotions
- 📈 Mood history trend chart
- 💾 Save/download results as CSV
- 🌗 Dark / Light mode toggle

## Tech Stack
| Layer | Technology |
|-------|-----------|
| Frontend | HTML5, CSS3, Vanilla JS |
| API | FastAPI + Uvicorn |
| Face + Emotion | FER library (OpenCV + TensorFlow) |
| Data | CSV file (mood_history.csv) |

## Setup & Run

### 1. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```
> First run downloads ~100MB of FER model weights automatically.

### 3. Start the server
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Open in browser
```
http://localhost:8000
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/predict/upload` | Analyse uploaded image file |
| POST | `/predict/base64` | Analyse base64-encoded image (webcam) |
| GET | `/history` | Get recent predictions (JSON) |
| DELETE | `/history` | Clear all history |
| GET | `/history/download` | Download history as CSV |

## Project Structure
```
mood_detector/
├── main.py              # FastAPI backend
├── requirements.txt
├── mood_history.csv     # Auto-created on first run
└── static/
    └── index.html       # Full frontend (single file)
```

## Detected Emotions
`happy` · `sad` · `angry` · `fear` · `surprise` · `disgust` · `neutral`

## Notes
- The FER library uses a pre-trained CNN on the FER2013 dataset.
- `mtcnn=False` uses OpenCV's faster Haar cascade face detector.
  Set `mtcnn=True` in `main.py` for better accuracy (requires `mtcnn` package).
- Make sure your browser allows camera access for webcam mode.
