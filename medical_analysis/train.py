"""Train the MediDoc-AI lab disease classifier (automatically uses CUDA GPU if available)."""
import json
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score

from medical_analysis.dataset import (
    FEATURE_COLS,
    MODEL_DIR,
    get_device,
    load_clean_data,
    make_loader,
    prepare_splits,
    save_scaler_stats,
    set_seed,
)
from medical_analysis.model import LabClassifier


def compute_class_weights(y_train: np.ndarray, num_classes: int, device: torch.device) -> torch.Tensor:
    """Balance loss across diseases so smaller classes are learned just as well."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / (num_classes * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_model(
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Using device: {device} ({gpu_name})")

    # 1. Load data & create stratified train/val/test splits
    df, label_map = load_clean_data()
    num_classes = len(label_map)
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler_stats = prepare_splits(df, seed=seed)
    save_scaler_stats(scaler_stats)

    pin_memory = device.type == "cuda"
    train_loader = make_loader(X_train, y_train, batch_size=batch_size, shuffle=True, pin_memory=pin_memory)
    val_loader = make_loader(X_val, y_val, batch_size=128, shuffle=False, pin_memory=pin_memory)
    test_loader = make_loader(X_test, y_test, batch_size=128, shuffle=False, pin_memory=pin_memory)

    # 2. Build model, weighted loss, optimizer, and LR scheduler
    model = LabClassifier(in_features=len(FEATURE_COLS), num_classes=num_classes).to(device)
    class_weights = compute_class_weights(y_train, num_classes, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )

    best_val_loss = float("inf")
    best_weights_path = MODEL_DIR / "lab_classifier.pt"
    no_improve = 0
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    # 3. Training loop with early stopping
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(yb)
            train_correct += (logits.argmax(dim=1) == yb).sum().item()
            train_total += len(yb)

        train_loss /= train_total
        train_acc = train_correct / train_total

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                val_loss += criterion(logits, yb).item() * len(yb)
                val_correct += (logits.argmax(dim=1) == yb).sum().item()
                val_total += len(yb)

        val_loss /= val_total
        val_acc = val_correct / val_total
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            no_improve = 0
            torch.save(model.state_dict(), best_weights_path)
        else:
            no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or no_improve == patience:
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
            )

        if no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch} (best val_loss={best_val_loss:.4f})")
            break

    # 4. Evaluate best checkpoint on held-out test set
    model.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=True))
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb.to(device))
            preds.extend(logits.argmax(dim=1).cpu().numpy())
            targets.extend(yb.numpy())

    test_acc = accuracy_score(targets, preds)
    macro_f1 = f1_score(targets, preds, average="macro")
    inv_map = {v: k for k, v in label_map.items()}
    target_names = [inv_map[i] for i in range(num_classes)]

    print(f"\nTest Accuracy : {test_acc:.4f}")
    print(f"Test Macro F1 : {macro_f1:.4f}\n")
    print(classification_report(targets, preds, target_names=target_names, zero_division=0))
    print("Saved best model to:", best_weights_path)

    history_path = MODEL_DIR / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    return {
        "model": model,
        "history": history,
        "test_acc": test_acc,
        "macro_f1": macro_f1,
        "targets": targets,
        "preds": preds,
        "target_names": target_names,
    }


if __name__ == "__main__":
    train_model()
