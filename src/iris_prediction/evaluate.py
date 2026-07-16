"""Évaluation du modèle sur le jeu de test + figures."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)

from . import config
from .data import load_data, split_data


def evaluate(verbose: bool = True) -> dict:
    model = joblib.load(config.MODEL_PATH)
    _, X_test, _, y_test = split_data(load_data())
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
    }
    if verbose:
        print(classification_report(y_test, y_pred, target_names=config.TARGET_NAMES))

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=config.TARGET_NAMES, ax=ax, cmap="Blues")
    ax.set_title("Matrice de confusion")
    fig.savefig(config.FIGURES_DIR / "confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    if verbose:
        print(f"Accuracy={metrics['accuracy']:.4f}  F1 macro={metrics['f1_macro']:.4f}")
    return metrics
