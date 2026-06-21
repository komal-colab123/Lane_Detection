# AI-Powered Smart Lane Detection & Driver Assistance System

> Real-time lane detection with CNN+CV hybrid pipeline, lane departure warnings,
> driver safety scoring, SQLite reports, and an LLM-powered chatbot assistant.

---

## Folder Structure

```
smart_lane_detection/
├── app.py                      # Flask application (main entry point)
├── requirements.txt
├── .env.example                # Copy to .env and add your API keys
├── lane_detection.db           # SQLite DB (auto-created on first run)
│
├── core/
│   ├── lane_detector.py        # Traditional CV: Canny + Hough pipeline
│   ├── cnn_model.py            # CNN lane segmenter (lightweight, no GPU needed)
│   ├── departure_warning.py    # Lane departure detection logic
│   ├── safety_score.py         # Driver safety score engine (0–100)
│   └── chatbot.py              # LLM chatbot (OpenAI / Gemini / fallback)
│
├── database/
│   └── db.py                   # SQLite ORM for violations & reports
│
├── templates/
│   └── index.html              # Single-page dashboard
│
└── static/
    ├── css/style.css           # Dark-theme UI styles
    ├── js/app.js               # Frontend logic
    ├── uploads/                # Uploaded images/videos (auto-created)
    └── results/                # Processed outputs (auto-created)
```

---

## Setup & Run

### 1. Clone / extract the project
```bash
cd smart_lane_detection
```

### 2. Create virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate      # Linux / macOS
venv\Scripts\activate         # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API keys (optional but recommended)
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY or GEMINI_API_KEY
```
> Without an API key, the chatbot works in smart rule-based fallback mode.

### 5. Run the app
```bash
python app.py
```

### 6. Open in browser
```
http://localhost:5000
```

---

## Features

### Detection Tab
| Feature | Description |
|---------|-------------|
| Image upload | Upload a road image and detect lanes |
| Video upload | Process full video with annotated output |
| Webcam | Live real-time lane detection stream |
| Detection modes | Hybrid (CNN+CV), Traditional (Hough), CNN-only |

### Alerts Panel
- Real-time alert feed per detection
- Color-coded: ✓ OK (green) · ⚠ Warning (orange) · 🔴 Danger (red)
- Departure direction (left/right) and offset shown

### Safety Score
- Starts at 100/100
- WARNING event: −3 points
- DANGER event: −8 points
- Grades: A (90+) · B (75–89) · C (60–74) · D (45–59) · F (<45)

### Dashboard Tab
- Today's violation count, left/right split, danger vs warning
- Average safety score across all sessions

### Reports Tab
- Per-session report table (score, grade, frames, violations)
- Full violation history with timestamp, direction, offset

### AI Assistant (Chatbot Tab)
Ask the assistant:
- *"Why did the alert come?"* → explains departure logic
- *"How many violations today?"* → pulls from live DB
- *"Give me driving tips"* → safety advice
- *"How is my score calculated?"* → scoring explanation

Powered by OpenAI GPT-4o-mini or Gemini 1.5 Flash (configurable via `.env`).

---

## Detection Pipeline (Hybrid Mode)

```
Input Frame
    │
    ├─ Traditional CV Pipeline (65% weight)
    │     Grayscale → Gaussian Blur → Canny → ROI Mask → HoughLinesP → Average
    │
    ├─ CNN Segmenter (35% weight)
    │     Lightweight CNN predicts lane mask
    │
    ├─ Weighted Fusion (addWeighted)
    │
    ├─ Departure Warning Check
    │     Lane centre vs frame centre → offset threshold
    │
    ├─ Safety Score Update
    │
    └─ SQLite Logging (violations + reports)
```

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | OpenAI API key for GPT-4o-mini chatbot |
| `GEMINI_API_KEY` | Google Gemini key for Gemini 1.5 Flash chatbot |
| `SECRET_KEY` | Flask session secret |
| `FLASK_ENV` | `development` or `production` |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/detect/image` | Detect lanes in uploaded image |
| POST | `/api/detect/video` | Process uploaded video |
| GET  | `/video_feed` | Webcam MJPEG stream |
| POST | `/api/webcam/start` | Start webcam capture |
| POST | `/api/webcam/stop` | Stop webcam capture |
| GET  | `/api/demo` | Run demo with synthetic road |
| POST | `/api/chat` | Send message to AI chatbot |
| GET  | `/api/reports/today` | Today's driving summary |
| GET  | `/api/reports/history` | Recent violation log |
| GET  | `/api/reports/all` | All session reports |

---

## Notes

- **No GPU required** — CNN runs on CPU, designed to be lightweight
- **Webcam** requires a connected camera (index 0). On servers/VMs without a camera, use image/video upload instead.
- **SQLite** database is auto-created at `lane_detection.db` on first run
- Tested with Python 3.10+ on Ubuntu, macOS, and Windows
