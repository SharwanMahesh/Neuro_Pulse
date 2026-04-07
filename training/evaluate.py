# ============================================================
# NeuroPulse -- Model Evaluation Script
# ============================================================
"""
Evaluates a trained classifier on the validation set and prints
a confusion matrix, classification report, and per-class metrics.

Usage:
    python training/evaluate.py
    python training/evaluate.py --model-path models/classifier.pt
"""

import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.config import load_config
from src.models import build_model


STATES = ["Focused", "Normal", "Overloaded", "Fatigued"]
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def print_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                           labels: list):
    """Print a text-based confusion matrix."""
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    # Header
    max_label = max(len(l) for l in labels)
    header = " " * (max_label + 2)
    for l in labels:
        header += f"{l[:6]:>7s}"
    print(header)
    print("-" * len(header))

    for i, row_label in enumerate(labels):
        row = f"{row_label:>{max_label}s}  "
        for j in range(n):
            row += f"{cm[i][j]:7d}"
        row += f"  | {np.sum(cm[i]):4d}"
        print(row)

    print("-" * len(header))
    # Column totals
    totals = " " * (max_label + 2)
    for j in range(n):
        totals += f"{np.sum(cm[:, j]):7d}"
    print(totals)

    return cm


def classification_report(y_true: np.ndarray, y_pred: np.ndarray,
                          labels: list):
    """Compute and print precision, recall, F1 per class."""
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    print(f"\n{'Class':>12s}  {'Precision':>9s}  {'Recall':>6s}  {'F1':>6s}  {'Support':>7s}")
    print("-" * 50)

    total_tp = 0
    total_support = 0
    f1_scores = []

    for i, name in enumerate(labels):
        tp = cm[i][i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        support = np.sum(cm[i, :])

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        print(f"{name:>12s}  {precision:9.3f}  {recall:6.3f}  {f1:6.3f}  {support:7d}")

        total_tp += tp
        total_support += support
        f1_scores.append(f1)

    accuracy = total_tp / total_support if total_support > 0 else 0.0
    macro_f1 = np.mean(f1_scores)

    print("-" * 50)
    print(f"{'Accuracy':>12s}  {'':>9s}  {'':>6s}  {accuracy:6.3f}  {total_support:7d}")
    print(f"{'Macro F1':>12s}  {'':>9s}  {'':>6s}  {macro_f1:6.3f}")

    return accuracy, macro_f1


def evaluate(args):
    """Main evaluation function."""
    print("=" * 60)
    print("  NeuroPulse -- Model Evaluation")
    print("=" * 60)
    print()

    # Load config
    config = load_config(args.config)
    clf_cfg = config.get("classifier", {})

    # Paths
    data_path = os.path.join(PROJECT_ROOT, "data", "processed", "training_data.npz")
    model_path = args.model_path or os.path.join(
        PROJECT_ROOT, clf_cfg.get("model_path", "models/classifier.pt"))

    # Load data
    if not os.path.exists(data_path):
        print(f"ERROR: Data not found: {data_path}")
        return

    data = np.load(data_path)
    X = torch.FloatTensor(data["X"])
    y = torch.LongTensor(data["y"])
    print(f"[Data] {X.shape[0]} samples, shape {X.shape}")

    # Load model
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found: {model_path}")
        print(f"Run 'python training/train_classifier.py' first.")
        return

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    saved_config = checkpoint.get("config", clf_cfg)
    model = build_model(saved_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"[Model] Loaded from: {model_path}")
    print(f"  Type: {saved_config.get('model_type', 'bilstm')}")
    print(f"  Trained to epoch: {checkpoint.get('epoch', '?')}")
    print(f"  Val accuracy at save: {checkpoint.get('val_acc', '?'):.3f}")

    # Run predictions on all data
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            logits = model(X_batch)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.numpy())
            all_labels.extend(y_batch.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Print results
    print("\n--- Confusion Matrix ---")
    print("(rows=actual, cols=predicted)\n")
    cm = print_confusion_matrix(all_labels, all_preds, STATES)

    accuracy, macro_f1 = classification_report(all_labels, all_preds, STATES)

    print(f"\n[OK] Evaluation complete. "
          f"Accuracy={accuracy:.3f}, Macro-F1={macro_f1:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NeuroPulse Model Evaluation"
    )
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to trained model .pt file")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config.yaml")

    args = parser.parse_args()
    evaluate(args)
