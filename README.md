# 🧠 NeuroPulse — Real-Time Cognitive State Detection

A real-time system that detects **facial features** from a webcam using **YOLO** and classifies **cognitive state** using a **temporal deep learning model** (BiLSTM).

## Architecture

```
Webcam → YOLO Detection → Feature Preprocessing → BiLSTM Classifier → State + Recommendations
```

### Cognitive States
| State | Sentiment | Example Recommendations |
|---|---|---|
| **Focused** | ✅ Positive | "You Are Focused", "Excellent Work" |
| **Normal** | ✅ Positive | "Keep Going", "You're Doing Great" |
| **Overloaded** | ⚠️ Negative | "Take a Break", "Adjust Task Assignment" |
| **Fatigued** | ⚠️ Negative | "Hydrate", "Rest Your Eyes" |

## Tech Stack
- **Detection**: Ultralytics YOLOv8
- **Deep Learning**: PyTorch (BiLSTM temporal classifier)
- **Vision**: OpenCV
- **Backend**: FastAPI
- **Dashboard**: Streamlit
- **Storage**: JSON / SQLite

## Quick Start

### 1. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run self-test (no webcam needed)
```bash
python main.py --test
```

### 4. Run with webcam
```bash
python main.py
```
Press **`q`** to quit.

## Project Structure
```
NeuroPulse/
├── main.py              # Entry point
├── config.yaml          # Central configuration
├── requirements.txt     # Python dependencies
├── src/                 # Core source modules
│   ├── config.py        # Config loader
│   ├── camera.py        # Webcam stream
│   ├── detector.py      # YOLO face/feature detection
│   ├── preprocessor.py  # Feature normalization & windowing
│   ├── classifier.py    # Temporal deep learning classifier
│   ├── output.py        # State mapping & recommendations
│   └── pipeline.py      # Pipeline orchestrator
├── models/              # Trained model weights
├── data/                # Datasets
├── training/            # Training scripts
├── api/                 # FastAPI backend
├── dashboard/           # Streamlit UI
├── tests/               # Unit tests
├── notebooks/           # Jupyter exploration
└── logs/                # Session logs
```

## Development Phases
- **Phase 0**: ✅ Environment setup, scaffold, minimal runnable demo
- **Phase 1**: YOLO face/eye/yawn detection integration
- **Phase 2**: Feature preprocessing & temporal windowing
- **Phase 3**: BiLSTM temporal classifier training
- **Phase 4**: Output module & recommendation engine
- **Phase 5**: FastAPI backend & Streamlit dashboard
- **Phase 6**: Integration testing & optimization

## License
Academic / Educational Use
