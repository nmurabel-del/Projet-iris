"""Prédiction pour de nouvelles fleurs."""
import joblib
import pandas as pd

from . import config


def predict(features: list[float]) -> dict:
    """features = [sepal_length, sepal_width, petal_length, petal_width] (cm)."""
    if len(features) != 4:
        raise ValueError("Il faut exactement 4 valeurs : sépale (L, l) et pétale (L, l).")
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError("Modèle introuvable. Lance d'abord : python main.py train")

    model = joblib.load(config.MODEL_PATH)
    X = pd.DataFrame([features], columns=config.FEATURE_NAMES)
    idx = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    return {
        "species": config.TARGET_NAMES[idx],
        "probabilities": {n: round(float(p), 4) for n, p in zip(config.TARGET_NAMES, proba)},
    }
