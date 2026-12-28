"""Evaluate the saved MediDoc-AI model and predict disease for a single patient."""
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from medical_analysis.dataset import (
    FEATURE_COLS,
    MODEL_DIR,
    get_device,
    load_clean_data,
    load_scaler_stats,
    make_loader,
    prepare_splits,
    scale_features,
)
from medical_analysis.model import LabClassifier


def load_trained_model(
    weights_path: Path = MODEL_DIR / "lab_classifier.pt",
    device: torch.device | None = None,
) -> tuple[LabClassifier, dict[str, int], dict[str, Any], torch.device]:
    device = device or get_device()
    _, label_map = load_clean_data()
    scaler_stats = load_scaler_stats()

    model = LabClassifier(in_features=len(FEATURE_COLS), num_classes=len(label_map)).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()
    return model, label_map, scaler_stats, device


def evaluate_saved_model(seed: int = 42) -> dict[str, Any]:
    df, label_map = load_clean_data()
    _, _, (X_test, y_test), _ = prepare_splits(df, seed=seed)
    model, _, _, device = load_trained_model()

    test_loader = make_loader(X_test, y_test, batch_size=128, shuffle=False)
    preds, targets = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb.to(device))
            preds.extend(logits.argmax(dim=1).cpu().numpy())
            targets.extend(yb.numpy())

    acc = accuracy_score(targets, preds)
    macro_f1 = f1_score(targets, preds, average="macro")
    inv_map = {v: k for k, v in label_map.items()}
    target_names = [inv_map[i] for i in range(len(label_map))]
    cm = confusion_matrix(targets, preds)

    print(f"Device        : {device}")
    print(f"Test Accuracy : {acc:.4f}")
    print(f"Test Macro F1 : {macro_f1:.4f}\n")
    print(classification_report(targets, preds, target_names=target_names, zero_division=0))
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "confusion_matrix": cm,
        "target_names": target_names,
    }


def predict_patient(patient: dict[str, Any]) -> dict[str, Any]:
    """Predict disease and confidence for one patient's lab values."""
    model, label_map, scaler_stats, device = load_trained_model()
    inv_map = {v: k for k, v in label_map.items()}

    row = dict(patient)
    if "Gender_id" not in row and "Gender" in row:
        row["Gender_id"] = 1 if str(row["Gender"]).strip().lower() == "male" else 0

    raw_x = np.array([[float(row[col]) for col in FEATURE_COLS]], dtype=np.float32)
    scaled_x = scale_features(raw_x, scaler_stats)

    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(scaled_x, device=device)), dim=1)[0].cpu().numpy()

    best_idx = int(np.argmax(probs))
    return {
        "predicted_disease": inv_map[best_idx],
        "confidence": float(probs[best_idx]),
        "probabilities": {inv_map[i]: round(float(p), 4) for i, p in enumerate(probs)},
    }


if __name__ == "__main__":
    evaluate_saved_model()

    sample_patient = {
        "Gender": "Female",
        "Age": 45,
        "Hemoglobin": 5.5,
        "RBC": 1.2,
        "WBC": 7800,
        "AST": 22,
        "ALT": 26,
        "Cholesterol": 212,
        "Spirometry": 4.0,
        "Creatinine": 1.0,
        "Glucose": 85,
        "Lipase": 95,
        "Troponin": 0.01,
    }
    result = predict_patient(sample_patient)
    print("Sample prediction:", result["predicted_disease"], f"({result['confidence']*100:.2f}%)")
