# ============================================================
# NeuroPulse -- Training Data Collector
# ============================================================
"""
Records labeled training data from the live webcam for the
cognitive state classifier.

Usage:
    python training/collect_data.py --state Focused --duration 60
    python training/collect_data.py --state Fatigued --duration 60

This runs the detection + preprocessing pipeline and saves the
feature vectors with a user-specified label. Collects one
labeled window per stride.

Output:
    data/processed/training_data.npz  (appended each run)
        X: (N, window_size, feature_dim) feature windows
        y: (N,) integer labels [0=Focused, 1=Normal, 2=Overloaded, 3=Fatigued]
"""

import os
import sys
import time
import argparse
import numpy as np
import cv2

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.camera import CameraStream
from src.detector import FaceDetector
from src.preprocessor import FeaturePreprocessor


STATES = ["Focused", "Normal", "Overloaded", "Fatigued"]
STATE_TO_IDX = {s: i for i, s in enumerate(STATES)}


def collect(state_label: str, duration_sec: int, config_path: str = None):
    """
    Collect labeled feature windows from webcam.

    Args:
        state_label: One of "Focused", "Normal", "Overloaded", "Fatigued".
        duration_sec: How many seconds to record.
        config_path: Optional path to config.yaml.
    """
    if state_label not in STATE_TO_IDX:
        print(f"ERROR: Unknown state '{state_label}'.")
        print(f"Valid states: {STATES}")
        return

    state_idx = STATE_TO_IDX[state_label]

    # Load config
    config = load_config(config_path)
    cam_cfg = config.get("camera", {})
    det_cfg = config.get("detector", {})
    pre_cfg = config.get("preprocessing", {})

    window_size = pre_cfg.get("window_size", 60)
    window_stride = pre_cfg.get("window_stride", 5)
    target_fps = cam_cfg.get("fps", 30)

    print("=" * 60)
    print(f"  NeuroPulse -- Data Collection")
    print(f"  Label: {state_label} (index={state_idx})")
    print(f"  Duration: {duration_sec}s (~{duration_sec * target_fps} frames)")
    print(f"  Window: {window_size} frames, stride: {window_stride}")
    print("=" * 60)
    print()

    # Initialize components
    camera = CameraStream(
        index=cam_cfg.get("index", 0),
        width=cam_cfg.get("width", 640),
        height=cam_cfg.get("height", 480),
        target_fps=target_fps,
    )
    detector = FaceDetector(det_cfg)
    preprocessor = FeaturePreprocessor(pre_cfg)

    if not camera.open():
        print("ERROR: Failed to open camera.")
        return

    collected_X = []
    collected_y = []
    frames_since_last_window = 0
    start_time = time.time()

    print("[Collector] Recording... Press 'q' to stop early.\n")

    try:
        while True:
            elapsed = time.time() - start_time
            if elapsed >= duration_sec:
                break

            frame = camera.read_frame()
            if frame is None:
                break

            # Detect + preprocess
            detection = detector.detect(frame)
            smoothed = preprocessor.process(detection)
            frames_since_last_window += 1

            # Collect window when ready and at stride interval
            if preprocessor.is_window_ready() and frames_since_last_window >= window_stride:
                window = preprocessor.get_window()
                collected_X.append(window.copy())
                collected_y.append(state_idx)
                frames_since_last_window = 0

                # Progress display
                n = len(collected_X)
                remaining = duration_sec - elapsed
                print(f"  [{elapsed:.0f}s/{duration_sec}s] "
                      f"Window #{n} collected | "
                      f"{remaining:.0f}s remaining", end="\r")

            # Show preview with label overlay
            h, w = frame.shape[:2]
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 40), (30, 30, 30), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

            # Recording indicator (red dot)
            cv2.circle(frame, (20, 20), 8, (0, 0, 255), -1)
            cv2.putText(frame, f"REC | {state_label} | {elapsed:.0f}s/{duration_sec}s",
                        (40, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, f"Windows: {len(collected_X)}",
                        (w - 160, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (200, 200, 200), 1, cv2.LINE_AA)

            # Face detection status
            if detection.face_detected and detection.face_bbox:
                x1, y1, x2, y2 = detection.face_bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            cv2.imshow("NeuroPulse - Data Collection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                print("\n[Collector] Stopped early by user.")
                break

    except KeyboardInterrupt:
        print("\n[Collector] Interrupted.")

    finally:
        camera.release()
        detector.release()
        cv2.destroyAllWindows()

    # Save collected data
    if len(collected_X) == 0:
        print("\n[Collector] No windows collected. Exiting.")
        return

    X_new = np.array(collected_X, dtype=np.float32)
    y_new = np.array(collected_y, dtype=np.int64)

    print(f"\n[Collector] Collected {len(collected_X)} windows.")
    print(f"  X shape: {X_new.shape}")
    print(f"  y shape: {y_new.shape}")

    # Append to existing data file or create new
    data_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "processed", "training_data.npz"
    )
    os.makedirs(os.path.dirname(data_path), exist_ok=True)

    if os.path.exists(data_path):
        existing = np.load(data_path)
        X_old = existing["X"]
        y_old = existing["y"]
        X_combined = np.concatenate([X_old, X_new], axis=0)
        y_combined = np.concatenate([y_old, y_new], axis=0)
        print(f"  Appended to existing data: {X_old.shape[0]} + {X_new.shape[0]} = {X_combined.shape[0]} total")
    else:
        X_combined = X_new
        y_combined = y_new
        print(f"  Created new data file.")

    np.savez(data_path, X=X_combined, y=y_combined)
    print(f"  Saved to: {data_path}")

    # Print label distribution
    print(f"\n  Label distribution:")
    for i, name in enumerate(STATES):
        count = int(np.sum(y_combined == i))
        print(f"    {name}: {count} windows")

    print(f"\n[OK] Data collection complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NeuroPulse Training Data Collector"
    )
    parser.add_argument("--state", type=str, required=True,
                        choices=STATES,
                        help="Cognitive state label to record")
    parser.add_argument("--duration", type=int, default=60,
                        help="Recording duration in seconds (default: 60)")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config.yaml")

    args = parser.parse_args()
    collect(args.state, args.duration, args.config)
