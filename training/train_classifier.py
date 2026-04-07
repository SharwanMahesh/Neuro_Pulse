# ============================================================
# NeuroPulse -- BiLSTM / GRU Training Script
# ============================================================
"""
Trains the temporal cognitive state classifier on collected data.

Usage:
    python training/train_classifier.py
    python training/train_classifier.py --epochs 50 --lr 0.001
    python training/train_classifier.py --model gru

Reads:  data/processed/training_data.npz
Saves:  models/classifier.pt
Logs:   logs/training_log.json
"""

import os
import sys
import json
import time
import argparse
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

from src.config import load_config
from src.models import build_model


STATES = ["Focused", "Normal", "Overloaded", "Fatigued"]
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_dataset(data_path: str):
    """Load and split training data."""
    if not os.path.exists(data_path):
        print(f"ERROR: Training data not found: {data_path}")
        print(f"Run 'python training/collect_data.py --state <STATE> --duration 60'")
        print(f"for each state to collect data first.")
        return None, None, None, None

    data = np.load(data_path)
    X = data["X"]  # (N, window_size, feature_dim)
    y = data["y"]  # (N,)

    print(f"[Dataset] Loaded {X.shape[0]} samples")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")

    # Print label distribution
    for i, name in enumerate(STATES):
        count = int(np.sum(y == i))
        pct = count / len(y) * 100
        print(f"  {name}: {count} ({pct:.1f}%)")

    # Convert to tensors
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.LongTensor(y)
    dataset = TensorDataset(X_tensor, y_tensor)

    # Split: 80% train, 20% validation
    n_val = max(1, int(len(dataset) * 0.2))
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val])

    print(f"  Train: {n_train}, Val: {n_val}")
    return train_set, val_set, X.shape, y


def compute_class_weights(y: np.ndarray, num_classes: int = 4) -> torch.Tensor:
    """
    Compute inverse-frequency class weights for imbalanced data.
    """
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)  # avoid division by zero
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes  # normalize
    return torch.FloatTensor(weights)


def train(args):
    """Main training loop."""
    print("=" * 60)
    print("  NeuroPulse -- Training Temporal Classifier")
    print("=" * 60)
    print()

    # Load config
    config = load_config(args.config)
    clf_cfg = config.get("classifier", {})

    # Override with CLI args
    if args.model:
        clf_cfg["model_type"] = args.model

    # Paths
    data_path = os.path.join(PROJECT_ROOT, "data", "processed", "training_data.npz")
    model_save_path = os.path.join(PROJECT_ROOT,
                                    clf_cfg.get("model_path", "models/classifier.pt"))
    log_path = os.path.join(PROJECT_ROOT, "logs", "training_log.json")

    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    # Load data
    train_set, val_set, data_shape, y_all = load_dataset(data_path)
    if train_set is None:
        return

    # DataLoaders
    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size,
                            shuffle=False, drop_last=False)

    # Build model
    device = torch.device(clf_cfg.get("device", "cpu"))
    model = build_model(clf_cfg).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[Model] {clf_cfg.get('model_type', 'bilstm').upper()}")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Device: {device}")

    # Loss with class weights for imbalanced data
    class_weights = compute_class_weights(y_all, num_classes=4).to(device)
    print(f"  Class weights: {class_weights.tolist()}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer + scheduler
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # Training loop
    print(f"\n[Training] Epochs: {args.epochs}, LR: {args.lr}, "
          f"Batch: {args.batch_size}")
    print("-" * 60)

    best_val_acc = 0.0
    best_val_loss = float('inf')
    training_log = []
    patience_counter = 0
    early_stop_patience = 15

    for epoch in range(1, args.epochs + 1):
        # --- Train ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * X_batch.size(0)
            preds = logits.argmax(dim=1)
            train_correct += (preds == y_batch).sum().item()
            train_total += X_batch.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total

        # --- Validate ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                logits = model(X_batch)
                loss = criterion(logits, y_batch)

                val_loss += loss.item() * X_batch.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == y_batch).sum().item()
                val_total += X_batch.size(0)

        val_loss /= max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)

        scheduler.step(val_loss)

        # Log
        epoch_log = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "lr": optimizer.param_groups[0]["lr"],
        }
        training_log.append(epoch_log)

        # Print progress
        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            patience_counter = 0
            marker = " *BEST*"

            # Save best model
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "config": clf_cfg,
            }, model_save_path)
        else:
            patience_counter += 1

        print(f"  Epoch {epoch:3d}/{args.epochs} | "
              f"Train: loss={train_loss:.4f} acc={train_acc:.3f} | "
              f"Val: loss={val_loss:.4f} acc={val_acc:.3f}{marker}")

        # Early stopping
        if patience_counter >= early_stop_patience:
            print(f"\n  Early stopping at epoch {epoch} "
                  f"(no improvement for {early_stop_patience} epochs)")
            break

    # Save training log
    with open(log_path, "w") as f:
        json.dump({
            "model_type": clf_cfg.get("model_type", "bilstm"),
            "best_val_acc": best_val_acc,
            "best_val_loss": best_val_loss,
            "total_epochs": len(training_log),
            "epochs": training_log,
        }, f, indent=2)

    print()
    print("=" * 60)
    print(f"  Training complete!")
    print(f"  Best val accuracy: {best_val_acc:.3f}")
    print(f"  Model saved to: {model_save_path}")
    print(f"  Log saved to: {log_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NeuroPulse Classifier Training"
    )
    parser.add_argument("--epochs", type=int, default=30,
                        help="Number of training epochs (default: 30)")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Learning rate (default: 0.001)")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Batch size (default: 16)")
    parser.add_argument("--model", type=str, default=None,
                        choices=["bilstm", "gru"],
                        help="Override model type from config")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config.yaml")

    args = parser.parse_args()
    train(args)
