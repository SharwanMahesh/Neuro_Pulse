# ============================================================
# NeuroPulse — Cognitive State Classifier (Placeholder)
# ============================================================
"""
Placeholder classifier for Phase 0.

In Phase 3, this will contain:
  - BiLSTM / GRU / Temporal CNN model definition
  - Inference from sliding window feature sequences
  - Model loading from checkpoint

For now, returns randomized predictions to validate the pipeline.
"""

import random
import numpy as np


# Cognitive state labels (must match config.yaml)
STATES = ["Focused", "Normal", "Overloaded", "Fatigued"]


class CognitiveClassifier:
    """
    Placeholder cognitive state classifier.

    Phase 0: Returns weighted-random predictions.
    Phase 3: BiLSTM model with real inference.
    """

    def __init__(self, config: dict):
        """
        Initialize classifier.

        Args:
            config: Classifier section from config.yaml.
        """
        self.model_type = config.get("model_type", "bilstm")
        self.input_dim = config.get("input_dim", 9)
        self.hidden_dim = config.get("hidden_dim", 64)
        self.num_layers = config.get("num_layers", 2)
        self.num_classes = config.get("num_classes", 4)
        self.device = config.get("device", "cpu")

        # In Phase 0, no real model is loaded
        self._model = None
        self._call_count = 0

        print(f"[CognitiveClassifier] Initialized (PLACEHOLDER mode)")
        print(f"  Model type: {self.model_type}")
        print(f"  Architecture: input={self.input_dim} -> "
              f"hidden={self.hidden_dim} x {self.num_layers} -> "
              f"classes={self.num_classes}")

    def predict(self, window: np.ndarray = None) -> dict:
        """
        Predict cognitive state from a feature window.

        Args:
            window: Feature window of shape (window_size, feature_dim).
                    Ignored in Phase 0 (placeholder).

        Returns:
            Dictionary with:
                - "state": predicted state label (str)
                - "state_index": predicted state index (int)
                - "confidence": prediction confidence (float)
                - "probabilities": per-class probabilities (list)
        """
        self._call_count += 1

        self._call_count += 1

        # Fallback to normal if window is not ready (startup)
        if window is None or len(window) < self.input_dim:
            return {
                "state": "Normal",
                "state_index": 1,
                "confidence": 0.5,
                "probabilities": [0.25, 0.25, 0.25, 0.25],
            }

        # --- Phase 1: Rule-based Heuristic Classifier ---
        # Instead of random predictions, we use the temporal window
        # Feature indices:
        # 0: left_eye, 1: right_eye, 2: ear, 3: blink_rate, 4: yawn
        # 5: yawn_freq, 6: pitch, 7: yaw, 8: face_conf

        # Average features over the entire temporal window (e.g. 60 frames / 2 sec)
        avg_feats = np.mean(window, axis=0)
        
        avg_left_eye = avg_feats[0]
        avg_right_eye = avg_feats[1]
        avg_blink_rate = avg_feats[3]
        avg_yawn = avg_feats[4]
        avg_pitch = avg_feats[6]
        avg_yaw = avg_feats[7]
        avg_face_conf = avg_feats[8]

        # Determine state heuristic
        state_idx = 1  # Default: Normal
        confidence = 0.85  # Default heavily to Normal

        # Rule 1: FATIGUED
        # If eyes are mostly closed over 2 seconds OR yawning detected
        if (avg_left_eye < 0.4 and avg_right_eye < 0.4) or avg_yawn > 0.3:
            state_idx = 3  # Fatigued
            confidence = 0.85
            if avg_yawn > 0.5: confidence = 0.95

        # Rule 2: OVERLOADED / DISTRACTED
        # Very high blink rate OR head turned severely away continuously
        elif avg_blink_rate > 0.7 or abs(avg_yaw) > 0.85 or abs(avg_pitch) > 0.85:
            state_idx = 2  # Overloaded
            confidence = 0.80

        # Rule 3: FOCUSED
        # If head is perfectly straight, face is detected, eyes wide open
        elif abs(avg_yaw) < 0.15 and abs(avg_pitch) < 0.15 and avg_left_eye > 0.8 and avg_face_conf > 0.8:
            state_idx = 0  # Focused
            confidence = 0.75

        # Build probabilities
        probs = [0.1, 0.1, 0.1, 0.1]
        probs[state_idx] = confidence
        remaining = 1.0 - confidence
        for i in range(4):
            if i != state_idx:
                probs[i] += remaining / 3.0

        state_label = STATES[state_idx]

        return {
            "state": state_label,
            "state_index": state_idx,
            "confidence": confidence,
            "probabilities": probs,
        }

    def is_loaded(self) -> bool:
        """Check if a real model is loaded."""
        return self._model is not None


# ---- Quick self-test ----
if __name__ == "__main__":
    classifier = CognitiveClassifier({
        "model_type": "bilstm",
        "input_dim": 9,
        "hidden_dim": 64,
        "num_layers": 2,
        "num_classes": 4,
    })

    print("\nRunning 10 predictions:")
    for i in range(10):
        result = classifier.predict()
        print(f"  Pred {i+1}: {result['state']} "
              f"(conf={result['confidence']:.2f}, "
              f"probs={[f'{p:.2f}' for p in result['probabilities']]})")
