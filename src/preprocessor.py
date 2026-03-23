# ============================================================
# NeuroPulse — Feature Preprocessor (Placeholder)
# ============================================================
"""
Preprocesses raw detections into normalized, smoothed feature vectors
and manages the sliding window buffer for the temporal classifier.

Phase 0: Passes through dummy features with basic smoothing.
Phase 2: Full implementation with EMA smoothing, blink/yawn rates.
"""

import numpy as np
from collections import deque


class FeaturePreprocessor:
    """
    Converts per-frame Detection objects into normalized feature vectors
    and maintains a sliding window buffer.

    Feature vector (9 dimensions):
        [0] left_eye_open       — smoothed [0, 1]
        [1] right_eye_open      — smoothed [0, 1]
        [2] ear                 — smoothed eye aspect ratio [0, 0.5]
        [3] blink_rate          — blinks per minute (accumulated)
        [4] yawn_detected       — smoothed [0, 1]
        [5] yawn_frequency      — yawns per window (accumulated)
        [6] head_pitch          — normalized [-1, 1]
        [7] head_yaw            — normalized [-1, 1]
        [8] face_confidence     — raw [0, 1]
    """

    def __init__(self, config: dict):
        """
        Initialize preprocessor.

        Args:
            config: Preprocessing section from config.yaml.
        """
        self.feature_dim = config.get("feature_dim", 9)
        self.alpha = config.get("smoothing_alpha", 0.3)
        self.window_size = config.get("window_size", 60)
        self.window_stride = config.get("window_stride", 5)

        # EMA state (smoothed values)
        self._ema = np.zeros(self.feature_dim, dtype=np.float32)
        self._initialized = False

        # Sliding window buffer
        self._buffer = deque(maxlen=self.window_size)

        # Blink/yawn counters
        self._blink_count = 0
        self._yawn_count = 0
        self._frame_count = 0
        self._prev_eye_open = True

        print(f"[FeaturePreprocessor] Initialized")
        print(f"  Feature dim: {self.feature_dim}")
        print(f"  EMA alpha: {self.alpha}")
        print(f"  Window size: {self.window_size}")

    def extract_features(self, detection) -> np.ndarray:
        """
        Convert a Detection object to a raw feature vector.

        Args:
            detection: Detection object from the detector module.

        Returns:
            Numpy array of shape (feature_dim,).
        """
        self._frame_count += 1

        # --- Detect blink events ---
        avg_eye = (detection.left_eye_open + detection.right_eye_open) / 2.0
        eye_open = avg_eye > 0.5
        if self._prev_eye_open and not eye_open:
            self._blink_count += 1
        self._prev_eye_open = eye_open

        # --- Detect yawn events ---
        if detection.yawn_detected > 0.5:
            self._yawn_count += 1

        # --- Build raw feature vector ---
        # Blink rate: blinks per minute (assume 30 FPS)
        elapsed_sec = self._frame_count / 30.0
        blink_rate = (self._blink_count / max(elapsed_sec, 1.0)) * 60.0

        # Yawn frequency: yawns in current window
        yawn_freq = min(self._yawn_count, 10) / 10.0  # normalize to [0, 1]

        raw = np.array([
            detection.left_eye_open,
            detection.right_eye_open,
            detection.ear,
            min(blink_rate / 60.0, 1.0),        # normalize to [0, 1]
            detection.yawn_detected,
            yawn_freq,
            np.clip(detection.head_pitch / 45.0, -1.0, 1.0),  # normalize
            np.clip(detection.head_yaw / 45.0, -1.0, 1.0),
            detection.face_confidence,
        ], dtype=np.float32)

        return raw

    def smooth(self, raw_features: np.ndarray) -> np.ndarray:
        """
        Apply Exponential Moving Average (EMA) smoothing.

        Args:
            raw_features: Raw feature vector of shape (feature_dim,).

        Returns:
            Smoothed feature vector of shape (feature_dim,).
        """
        if not self._initialized:
            self._ema = raw_features.copy()
            self._initialized = True
        else:
            self._ema = self.alpha * raw_features + (1 - self.alpha) * self._ema

        return self._ema.copy()

    def update_window(self, smoothed_features: np.ndarray):
        """
        Add smoothed features to the sliding window buffer.

        Args:
            smoothed_features: Smoothed feature vector of shape (feature_dim,).
        """
        self._buffer.append(smoothed_features)

    def get_window(self) -> np.ndarray:
        """
        Get the current sliding window as a 2D array.

        Returns:
            Numpy array of shape (window_size, feature_dim) if buffer is full,
            or None if not enough frames have been collected.
        """
        if len(self._buffer) < self.window_size:
            return None

        return np.array(list(self._buffer), dtype=np.float32)

    def is_window_ready(self) -> bool:
        """Check if the sliding window buffer is full."""
        return len(self._buffer) >= self.window_size

    def process(self, detection) -> np.ndarray:
        """
        Full preprocessing pipeline: extract → smooth → buffer.

        Args:
            detection: Detection object from the detector module.

        Returns:
            Smoothed feature vector of shape (feature_dim,).
        """
        raw = self.extract_features(detection)
        smoothed = self.smooth(raw)
        self.update_window(smoothed)
        return smoothed

    def reset(self):
        """Reset all internal state."""
        self._ema = np.zeros(self.feature_dim, dtype=np.float32)
        self._initialized = False
        self._buffer.clear()
        self._blink_count = 0
        self._yawn_count = 0
        self._frame_count = 0
        self._prev_eye_open = True


# ---- Quick self-test ----
if __name__ == "__main__":
    from detector import Detection

    preprocessor = FeaturePreprocessor({
        "feature_dim": 9,
        "smoothing_alpha": 0.3,
        "window_size": 10,  # small window for testing
    })

    print("\nProcessing 15 dummy frames:")
    for i in range(15):
        det = Detection()
        det.face_detected = True
        det.left_eye_open = 0.8
        det.right_eye_open = 0.9
        det.ear = 0.3
        det.yawn_detected = 0.1
        det.head_pitch = 2.0
        det.head_yaw = -1.0
        det.face_confidence = 0.95

        smoothed = preprocessor.process(det)
        ready = preprocessor.is_window_ready()
        print(f"  Frame {i+1}: smoothed={smoothed[:3]}... window_ready={ready}")

    window = preprocessor.get_window()
    if window is not None:
        print(f"\nWindow shape: {window.shape}")
