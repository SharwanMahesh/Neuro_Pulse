# ============================================================
# NeuroPulse -- FastAPI Backend
# ============================================================
"""
REST API for NeuroPulse cognitive state detection system.

Endpoints:
    GET  /                - Health check
    GET  /status          - Current pipeline status & latest prediction
    GET  /history         - Prediction history (last N entries)
    GET  /metrics         - Session metrics (avg confidence, state distribution)
    POST /start           - Start the pipeline
    POST /stop            - Stop the pipeline

Usage:
    python api/server.py
    uvicorn api.server:app --host 127.0.0.1 --port 8000
"""

import os
import sys
import time
import threading
from datetime import datetime

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from src.config import load_config

# ============================================================
# App setup
# ============================================================

app = FastAPI(
    title="NeuroPulse API",
    description="Real-time cognitive state detection API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# In-memory state (shared with pipeline thread)
# ============================================================

class AppState:
    """Shared application state."""
    def __init__(self):
        self.pipeline_running = False
        self.latest_prediction = None
        self.history = []
        self.start_time = None
        self.total_frames = 0
        self.pipeline_thread = None
        self.config = None

state = AppState()


# ============================================================
# Response models
# ============================================================

class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str


class PredictionResponse(BaseModel):
    state: str
    state_index: int
    confidence: float
    sentiment: str
    recommendation: str
    frame: int
    timestamp: str


class StatusResponse(BaseModel):
    pipeline_running: bool
    classifier_mode: str
    total_frames: int
    uptime_seconds: float
    latest_prediction: Optional[dict] = None


class MetricsResponse(BaseModel):
    total_predictions: int
    avg_confidence: float
    state_distribution: dict
    session_duration_seconds: float


# ============================================================
# Routes
# ============================================================

@app.get("/", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        version="0.1.0",
        timestamp=datetime.now().isoformat(),
    )


@app.get("/status", response_model=StatusResponse)
async def get_status():
    """Get current pipeline status and latest prediction."""
    uptime = 0.0
    if state.start_time:
        uptime = time.time() - state.start_time

    return StatusResponse(
        pipeline_running=state.pipeline_running,
        classifier_mode="heuristic",
        total_frames=state.total_frames,
        uptime_seconds=round(uptime, 1),
        latest_prediction=state.latest_prediction,
    )


@app.get("/history")
async def get_history(limit: int = 50):
    """Get recent prediction history."""
    entries = state.history[-limit:]
    return {
        "total": len(state.history),
        "returned": len(entries),
        "entries": entries,
    }


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Get session metrics."""
    total = len(state.history)
    uptime = 0.0
    if state.start_time:
        uptime = time.time() - state.start_time

    if total == 0:
        return MetricsResponse(
            total_predictions=0,
            avg_confidence=0.0,
            state_distribution={},
            session_duration_seconds=round(uptime, 1),
        )

    avg_conf = sum(e.get("confidence", 0) for e in state.history) / total

    dist = {}
    for e in state.history:
        s = e.get("state", "Unknown")
        dist[s] = dist.get(s, 0) + 1
    # Convert to percentages
    for k in dist:
        dist[k] = round(dist[k] / total * 100, 1)

    return MetricsResponse(
        total_predictions=total,
        avg_confidence=round(avg_conf, 3),
        state_distribution=dist,
        session_duration_seconds=round(uptime, 1),
    )


@app.post("/start")
async def start_pipeline():
    """Start the detection pipeline in a background thread."""
    if state.pipeline_running:
        return {"status": "already_running"}

    state.config = load_config()
    state.start_time = time.time()
    state.pipeline_running = True
    state.history = []

    def run_pipeline():
        """Background pipeline thread."""
        try:
            import cv2
            from src.camera import CameraStream
            from src.detector import FaceDetector
            from src.preprocessor import FeaturePreprocessor
            from src.classifier import CognitiveClassifier
            from src.output import OutputManager

            config = state.config
            cam_cfg = config.get("camera", {})

            camera = CameraStream(
                index=cam_cfg.get("index", 0),
                width=cam_cfg.get("width", 640),
                height=cam_cfg.get("height", 480),
                target_fps=cam_cfg.get("fps", 30),
            )
            detector = FaceDetector(config.get("detector", {}))
            preprocessor = FeaturePreprocessor(config.get("preprocessing", {}))
            classifier = CognitiveClassifier(config.get("classifier", {}))
            output_mgr = OutputManager(config)

            if not camera.open():
                state.pipeline_running = False
                return

            while state.pipeline_running:
                frame = camera.read_frame()
                if frame is None:
                    break

                frame_num = camera.get_frame_count()
                state.total_frames = frame_num

                detection = detector.detect(frame)
                preprocessor.process(detection)
                window = preprocessor.get_window()
                prediction = classifier.predict(window)
                result = output_mgr.process_prediction(prediction, frame_num)

                # Update shared state
                state.latest_prediction = result
                state.history.append(result)

                # Keep history bounded
                if len(state.history) > 5000:
                    state.history = state.history[-2500:]

            camera.release()
            detector.release()

        except Exception as e:
            print(f"[API] Pipeline error: {e}")
        finally:
            state.pipeline_running = False

    state.pipeline_thread = threading.Thread(target=run_pipeline, daemon=True)
    state.pipeline_thread.start()

    return {"status": "started"}


@app.post("/stop")
async def stop_pipeline():
    """Stop the detection pipeline."""
    if not state.pipeline_running:
        return {"status": "not_running"}

    state.pipeline_running = False
    return {"status": "stopped"}


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    import uvicorn

    config = load_config()
    api_cfg = config.get("api", {})

    host = api_cfg.get("host", "127.0.0.1")
    port = api_cfg.get("port", 8000)

    print(f"[NeuroPulse API] Starting on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)
