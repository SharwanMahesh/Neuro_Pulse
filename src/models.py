# ============================================================
# NeuroPulse -- Deep Learning Models for Cognitive State
# ============================================================
"""
PyTorch model definitions for temporal cognitive state classification.

Supported architectures:
  - BiLSTM  (Bidirectional Long Short-Term Memory)
  - GRU     (Gated Recurrent Unit)

Input:  (batch, seq_len, feature_dim)  e.g. (B, 60, 9)
Output: (batch, num_classes)           e.g. (B, 4)
"""

import torch
import torch.nn as nn


class BiLSTMClassifier(nn.Module):
    """
    Bidirectional LSTM for temporal sequence classification.

    Architecture:
        Input(B, T, F) -> BiLSTM(hidden) -> Dropout -> FC -> Softmax

    The final hidden states from both directions are concatenated
    and passed through a fully connected layer for classification.
    """

    def __init__(self, input_dim: int = 9, hidden_dim: int = 64,
                 num_layers: int = 2, num_classes: int = 4,
                 dropout: float = 0.3):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)
        # BiLSTM outputs hidden_dim * 2 (forward + backward)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, seq_len, input_dim).

        Returns:
            Logits tensor of shape (batch, num_classes).
        """
        # lstm_out: (batch, seq_len, hidden_dim * 2)
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Use the last time-step output from both directions
        # h_n shape: (num_layers * 2, batch, hidden_dim)
        # Take the last layer's forward and backward hidden states
        h_forward = h_n[-2]   # (batch, hidden_dim)
        h_backward = h_n[-1]  # (batch, hidden_dim)
        combined = torch.cat([h_forward, h_backward], dim=1)  # (batch, hidden_dim*2)

        out = self.dropout(combined)
        logits = self.fc(out)  # (batch, num_classes)
        return logits


class GRUClassifier(nn.Module):
    """
    Bidirectional GRU for temporal sequence classification.

    Lighter alternative to BiLSTM with fewer parameters.
    """

    def __init__(self, input_dim: int = 9, hidden_dim: int = 64,
                 num_layers: int = 2, num_classes: int = 4,
                 dropout: float = 0.3):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, seq_len, input_dim).

        Returns:
            Logits tensor of shape (batch, num_classes).
        """
        gru_out, h_n = self.gru(x)

        h_forward = h_n[-2]
        h_backward = h_n[-1]
        combined = torch.cat([h_forward, h_backward], dim=1)

        out = self.dropout(combined)
        logits = self.fc(out)
        return logits


def build_model(config: dict) -> nn.Module:
    """
    Factory function to build a model from config.

    Args:
        config: Classifier section from config.yaml.

    Returns:
        PyTorch model instance.
    """
    model_type = config.get("model_type", "bilstm").lower()
    params = {
        "input_dim": config.get("input_dim", 9),
        "hidden_dim": config.get("hidden_dim", 64),
        "num_layers": config.get("num_layers", 2),
        "num_classes": config.get("num_classes", 4),
        "dropout": config.get("dropout", 0.3),
    }

    if model_type == "bilstm":
        return BiLSTMClassifier(**params)
    elif model_type == "gru":
        return GRUClassifier(**params)
    else:
        raise ValueError(f"Unknown model type: {model_type}. "
                         f"Supported: bilstm, gru")


# ---- Quick self-test ----
if __name__ == "__main__":
    print("=== Model Architecture Test ===\n")

    for name, cls in [("BiLSTM", BiLSTMClassifier), ("GRU", GRUClassifier)]:
        model = cls(input_dim=9, hidden_dim=64, num_layers=2, num_classes=4)
        x = torch.randn(4, 60, 9)  # batch=4, seq=60, feat=9
        out = model(x)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"{name}: input={x.shape} -> output={out.shape}, "
              f"params={total_params:,}")

    print("\n[OK] All model tests passed.")
