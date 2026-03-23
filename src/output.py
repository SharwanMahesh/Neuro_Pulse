# ============================================================
# NeuroPulse — Output & Recommendation Module
# ============================================================
"""
Maps cognitive state predictions to:
  - Positive / Negative classification
  - Context-aware recommendation messages

Also handles logging predictions to JSON or SQLite.
"""

import json
import random
import time
from pathlib import Path
from datetime import datetime


class OutputManager:
    """
    Manages output display, recommendations, and prediction logging.
    """

    def __init__(self, config: dict):
        """
        Initialize output manager.

        Args:
            config: Full config dict (needs 'states', 'recommendations',
                    and 'output' sections).
        """
        # State classification
        self.positive_states = set(config.get("states", {}).get("positive", []))
        self.negative_states = set(config.get("states", {}).get("negative", []))

        # Recommendation messages per state
        self.recommendations = config.get("recommendations", {})

        # Logging settings
        output_cfg = config.get("output", {})
        self.log_to_console = output_cfg.get("log_to_console", True)
        self.log_to_file = output_cfg.get("log_to_file", False)
        self.storage_backend = output_cfg.get("storage_backend", "json")
        self.storage_path = Path(output_cfg.get("storage_path",
                                                 "logs/predictions.json"))

        # Ensure log directory exists
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)

        # Prediction history & state caching
        self._history = []
        self._last_state = "Normal"
        self._current_message = self.recommendations.get("Normal", ["Keep Going"])[0]

        print(f"[OutputManager] Initialized")
        print(f"  Positive states: {self.positive_states}")
        print(f"  Negative states: {self.negative_states}")
        print(f"  Storage: {self.storage_backend} -> {self.storage_path}")

    def classify_sentiment(self, state: str) -> str:
        """
        Classify a cognitive state as positive or negative.

        Args:
            state: Predicted state label.

        Returns:
            "POSITIVE" or "NEGATIVE".
        """
        if state in self.positive_states:
            return "POSITIVE"
        elif state in self.negative_states:
            return "NEGATIVE"
        else:
            return "UNKNOWN"

    def get_recommendation(self, state: str) -> str:
        """
        Get a recommendation message for the given state. Only updates when the state changes.

        Args:
            state: Predicted state label.

        Returns:
            A recommendation string.
        """
        if state != self._last_state:
            self._last_state = state
            messages = self.recommendations.get(state, ["Stay hydrated!"])
            self._current_message = random.choice(messages)
            
        return self._current_message

    def get_state_color(self, state: str) -> tuple:
        """
        Get a BGR color for the state (for OpenCV drawing).

        Args:
            state: Predicted state label.

        Returns:
            (B, G, R) color tuple.
        """
        colors = {
            "Focused":    (0, 200, 0),      # Green
            "Normal":     (200, 200, 0),     # Cyan
            "Overloaded": (0, 140, 255),     # Orange
            "Fatigued":   (0, 0, 220),       # Red
        }
        return colors.get(state, (200, 200, 200))

    def get_sentiment_icon(self, sentiment: str) -> str:
        """Get an icon string for the sentiment."""
        return "+" if sentiment == "POSITIVE" else "!"

    def process_prediction(self, prediction: dict, frame_num: int) -> dict:
        """
        Process a classifier prediction: classify, recommend, log.

        Args:
            prediction: Dict from CognitiveClassifier.predict().
            frame_num: Current frame number.

        Returns:
            Enriched prediction dict with sentiment, recommendation, etc.
        """
        state = prediction["state"]
        sentiment = self.classify_sentiment(state)
        recommendation = self.get_recommendation(state)
        color = self.get_state_color(state)

        result = {
            "frame": frame_num,
            "timestamp": datetime.now().isoformat(),
            "state": state,
            "confidence": prediction["confidence"],
            "sentiment": sentiment,
            "recommendation": recommendation,
            "color": color,
        }

        # Store in history
        self._history.append(result)

        # Console log
        if self.log_to_console:
            icon = self.get_sentiment_icon(sentiment)
            print(f"[Frame {frame_num:>5}] {icon} {state:>10} "
                  f"({sentiment}) | {recommendation}")

        return result

    def save_history(self):
        """Save prediction history to storage."""
        if not self._history:
            return

        if self.storage_backend == "json":
            with open(self.storage_path, "w", encoding="utf-8") as f:
                json.dump(self._history, f, indent=2, default=str)
            print(f"[OutputManager] Saved {len(self._history)} predictions "
                  f"to {self.storage_path}")

    def get_history(self) -> list:
        """Return prediction history."""
        return self._history.copy()


# ---- Quick self-test ----
if __name__ == "__main__":
    test_config = {
        "states": {
            "positive": ["Focused", "Normal"],
            "negative": ["Overloaded", "Fatigued"],
        },
        "recommendations": {
            "Focused": ["You Are Focused", "Excellent Work"],
            "Normal": ["Keep Going"],
            "Overloaded": ["Take a Break"],
            "Fatigued": ["Hydrate", "Rest Your Eyes"],
        },
        "output": {
            "log_to_console": True,
            "storage_backend": "json",
            "storage_path": "logs/test_predictions.json",
        },
    }

    output = OutputManager(test_config)

    for i, state in enumerate(["Focused", "Normal", "Overloaded", "Fatigued"]):
        pred = {"state": state, "confidence": 0.85}
        output.process_prediction(pred, frame_num=i + 1)

    output.save_history()
