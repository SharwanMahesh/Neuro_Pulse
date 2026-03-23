# ============================================================
# NeuroPulse -- Main Entry Point
# ============================================================
"""
NeuroPulse: Real-time Cognitive State Detection System

Launches the full pipeline:
    Webcam -> YOLO Detection -> Preprocessing -> BiLSTM Classifier -> Output

Usage:
    python main.py                  # Run with default config
    python main.py --config path    # Run with custom config
    python main.py --test           # Run self-test (no webcam)

Press 'q' in the video window to quit.
"""

import sys
import argparse

from src.config import load_config
from src.pipeline import NeuroPulsePipeline


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="NeuroPulse -- Cognitive State Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                  Run with default config
  python main.py --config c.yaml  Run with custom config file
  python main.py --test           Run component self-test
        """,
    )

    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="Path to config YAML file (default: config.yaml)",
    )

    parser.add_argument(
        "--test", "-t",
        action="store_true",
        help="Run component self-test without webcam",
    )

    return parser.parse_args()


def run_self_test():
    """
    Run a quick self-test of all components without a webcam.
    Validates that all modules load, configs parse, and the
    pipeline initializes correctly.
    """
    import numpy as np

    print("=" * 60)
    print("  NeuroPulse -- Component Self-Test")
    print("=" * 60)
    print()

    # 1. Config
    print("[TEST 1/6] Loading configuration...")
    try:
        config = load_config()
        print(f"  [OK] Config loaded: {len(config)} sections")
    except Exception as e:
        print(f"  [FAIL] Config failed: {e}")
        return False

    # 2. Camera (don't open, just init)
    print("[TEST 2/6] Initializing CameraStream...")
    try:
        from src.camera import CameraStream
        cam = CameraStream()
        print(f"  [OK] CameraStream initialized (index={cam.index})")
    except Exception as e:
        print(f"  [FAIL] CameraStream failed: {e}")
        return False

    # 3. Detector
    print("[TEST 3/6] Initializing FaceDetector...")
    try:
        from src.detector import FaceDetector
        detector = FaceDetector(config.get("detector", {}))
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        det = detector.detect(dummy_frame)
        print(f"  [OK] FaceDetector: {det}")
    except Exception as e:
        print(f"  [FAIL] FaceDetector failed: {e}")
        return False

    # 4. Preprocessor
    print("[TEST 4/6] Initializing FeaturePreprocessor...")
    try:
        from src.preprocessor import FeaturePreprocessor
        preprocessor = FeaturePreprocessor(config.get("preprocessing", {}))
        features = preprocessor.process(det)
        print(f"  [OK] Preprocessor: feature_dim={len(features)}, "
              f"window_ready={preprocessor.is_window_ready()}")
    except Exception as e:
        print(f"  [FAIL] Preprocessor failed: {e}")
        return False

    # 5. Classifier
    print("[TEST 5/6] Initializing CognitiveClassifier...")
    try:
        from src.classifier import CognitiveClassifier
        classifier = CognitiveClassifier(config.get("classifier", {}))
        pred = classifier.predict()
        print(f"  [OK] Classifier: state={pred['state']}, "
              f"confidence={pred['confidence']:.2f}")
    except Exception as e:
        print(f"  [FAIL] Classifier failed: {e}")
        return False

    # 6. Output
    print("[TEST 6/6] Initializing OutputManager...")
    try:
        from src.output import OutputManager
        output = OutputManager(config)
        result = output.process_prediction(pred, frame_num=1)
        print(f"  [OK] Output: sentiment={result['sentiment']}, "
              f"recommendation={result['recommendation']}")
    except Exception as e:
        print(f"  [FAIL] OutputManager failed: {e}")
        return False

    print()
    print("=" * 60)
    print("  ALL TESTS PASSED [OK]")
    print("=" * 60)
    return True


def main():
    """Main entry point."""
    args = parse_args()

    # --- Self-test mode ---
    if args.test:
        success = run_self_test()
        sys.exit(0 if success else 1)

    # --- Normal mode: run pipeline ---
    try:
        config = load_config(args.config)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    pipeline = NeuroPulsePipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
