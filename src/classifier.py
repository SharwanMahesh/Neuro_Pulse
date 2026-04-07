# ============================================================
# NeuroPulse -- Cognitive State Classifier
# ============================================================
"""
Temporal cognitive state classifier with two modes:

  1. DL Mode  - Loads a trained BiLSTM/GRU checkpoint and runs
                real PyTorch inference on the sliding window.
  2. Heuristic Mode - Falls back to rule-based classification
                when no trained model is available.

The mode is selected automatically at init based on whether
a model checkpoint file exists at the configured path.
"""

import os
import numpy as np

import torch
import torch.nn.functional as F

from src.models import build_model

# Cognitive state labels (must match config.yaml)
STATES = ["Focused", "Normal", "Overloaded", "Fatigued"]


class CognitiveClassifier:
    """
    Cognitive state classifier with DL inference + heuristic fallback.
    """

    def __init__(self, config: dict):
        """
        Initialize classifier. Tries to load a trained model checkpoint;
        falls back to heuristic rules if none found.

        Args:
            config: Classifier section from config.yaml.
        """
        self.model_type = config.get("model_type", "bilstm")
        self.input_dim = config.get("input_dim", 9)
        self.hidden_dim = config.get("hidden_dim", 64)
        self.num_layers = config.get("num_layers", 2)
        self.num_classes = config.get("num_classes", 4)
        self.dropout = config.get("dropout", 0.3)
        self.device = torch.device(config.get("device", "cpu"))

        self._model = None
        self._mode = "heuristic"
        self._call_count = 0

        # --- Try loading trained model ---
        model_path = config.get("model_path", "models/classifier.pt")
        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(
                    model_path, map_location=self.device, weights_only=False
                )
                saved_cfg = checkpoint.get("config", config)
                self._model = build_model(saved_cfg).to(self.device)
                self._model.load_state_dict(checkpoint["model_state_dict"])
                self._model.eval()
                self._mode = "deep_learning"

                val_acc = checkpoint.get("val_acc", 0)
                epoch = checkpoint.get("epoch", "?")
                print(f"[CognitiveClassifier] Loaded TRAINED model")
                print(f"  Checkpoint: {model_path}")
                print(f"  Type: {saved_cfg.get('model_type', 'bilstm').upper()}")
                print(f"  Epoch: {epoch}, Val accuracy: {val_acc:.3f}")
            except Exception as e:
                print(f"[CognitiveClassifier] WARNING: Failed to load model: {e}")
                print(f"  Falling back to heuristic mode.")
                self._model = None
                self._mode = "heuristic"
        else:
            print(f"[CognitiveClassifier] No trained model at '{model_path}'")
            print(f"  Using HEURISTIC mode (rule-based).")
            print(f"  To enable DL mode, run:")
            print(f"    python training/collect_data.py --state <STATE> --duration 60")
            print(f"    python training/train_classifier.py")

        print(f"  Mode: {self._mode.upper()}")
        print(f"  Architecture: input={self.input_dim} -> "
              f"hidden={self.hidden_dim} x {self.num_layers} -> "
              f"classes={self.num_classes}")

    def predict(self, window: np.ndarray = None) -> dict:
        """
        Predict cognitive state from a feature window.

        Args:
            window: Feature window of shape (window_size, feature_dim).
                    If None or too small, returns default Normal.

        Returns:
            Dictionary with state, state_index, confidence, probabilities.
        """
        self._call_count += 1

        # Fallback if window not ready
        if window is None or len(window) < self.input_dim:
            return {
                "state": "Normal",
                "state_index": 1,
                "confidence": 0.5,
                "probabilities": [0.25, 0.25, 0.25, 0.25],
            }

        if self._mode == "deep_learning":
            return self._predict_dl(window)
        else:
            return self._predict_heuristic(window)

    def _predict_dl(self, window: np.ndarray) -> dict:
        """
        Deep learning inference using the trained BiLSTM/GRU model.

        Args:
            window: Feature window (window_size, feature_dim).

        Returns:
            Prediction dictionary.
        """
        with torch.no_grad():
            # Add batch dimension: (1, seq_len, feature_dim)
            x = torch.FloatTensor(window).unsqueeze(0).to(self.device)
            logits = self._model(x)                     # (1, num_classes)
            probs = F.softmax(logits, dim=1).squeeze(0)  # (num_classes,)

            state_idx = int(probs.argmax())
            confidence = float(probs[state_idx])
            prob_list = probs.tolist()

        return {
            "state": STATES[state_idx],
            "state_index": state_idx,
            "confidence": confidence,
            "probabilities": prob_list,
        }

    def _predict_heuristic(self, window: np.ndarray) -> dict:
        """
        Rule-based heuristic classification from the temporal window.

        Feature indices:
            0: left_eye_open, 1: right_eye_open, 2: ear,
            3: blink_rate,    4: yawn_detected,  5: yawn_freq,
            6: head_pitch,    7: head_yaw,       8: face_confidence
        """
        avg = np.mean(window, axis=0)

        avg_left_eye  = avg[0]
        avg_right_eye = avg[1]
        avg_blink     = avg[3]
        avg_yawn      = avg[4]
        avg_pitch     = avg[6]
        avg_yaw       = avg[7]
        avg_conf      = avg[8]

        state_idx = 1        # Default: Normal
        confidence = 0.85

        # FATIGUED: prolonged eye closure or yawning
        if (avg_left_eye < 0.4 and avg_right_eye < 0.4) or avg_yawn > 0.3:
            state_idx = 3
            confidence = 0.85
            if avg_yawn > 0.5:
                confidence = 0.95

        # OVERLOADED: very high blink rate or head severely turned
        elif avg_blink > 0.7 or abs(avg_yaw) > 0.85 or abs(avg_pitch) > 0.85:
            state_idx = 2
            confidence = 0.80

        # FOCUSED: straight posture, eyes open, face detected
        elif (abs(avg_yaw) < 0.15 and abs(avg_pitch) < 0.15
              and avg_left_eye > 0.8 and avg_conf > 0.8):
            state_idx = 0
            confidence = 0.75

        # Build probability distribution
        probs = [0.05] * 4
        probs[state_idx] = confidence
        remaining = 1.0 - confidence
        for i in range(4):
            if i != state_idx:
                probs[i] += remaining / 3.0

        return {
            "state": STATES[state_idx],
            "state_index": state_idx,
            "confidence": confidence,
            "probabilities": probs,
        }

    def is_loaded(self) -> bool:
        """Check if a trained DL model is loaded."""
        return self._model is not None

    @property
    def mode(self) -> str:
        """Return the current classifier mode."""
        return self._mode


# ---- Quick self-test ----
if __name__ == "__main__":
    print("=== CognitiveClassifier Self-Test ===\n")

    classifier = CognitiveClassifier({
        "model_type": "bilstm",
        "input_dim": 9,
        "hidden_dim": 64,
        "num_layers": 2,
        "num_classes": 4,
        "model_path": "models/classifier.pt",
    })

    print(f"\nMode: {classifier.mode}")
    print(f"DL model loaded: {classifier.is_loaded()}")

    # Test with a dummy window
    dummy_window = np.random.rand(60, 9).astype(np.float32)
    result = classifier.predict(dummy_window)
    print(f"Prediction: {result['state']} "
          f"(conf={result['confidence']:.2f})")
    print(f"Probabilities: {[f'{p:.3f}' for p in result['probabilities']]}")
