"""Entraînement : compare les modèles par validation croisée, garde le meilleur."""
import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score

from . import config
from .data import load_data, split_data
from .models import get_models


def train(verbose: bool = True):
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                         random_state=config.RANDOM_STATE)
    scores = {}
    for name, pipe in get_models().items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        scores[name] = cv_scores.mean()
        if verbose:
            print(f"{name:<20} CV accuracy = {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    best_name = max(scores, key=scores.get)
    best_model = get_models()[best_name]
    best_model.fit(X_train, y_train)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, config.MODEL_PATH)
    if verbose:
        print(f"\nMeilleur modèle : {best_name} -> sauvegardé dans {config.MODEL_PATH}")
    return best_name, best_model, (X_test, y_test)
