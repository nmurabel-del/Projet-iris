"""Chargement et découpage des données."""
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from . import config


def load_data() -> pd.DataFrame:
    """Charge le dataset Iris dans un DataFrame (colonne 'species' = cible)."""
    iris = load_iris(as_frame=True)
    df = iris.frame.rename(columns={"target": "species"})
    return df


def split_data(df: pd.DataFrame):
    """Sépare en train/test de façon stratifiée."""
    X = df[config.FEATURE_NAMES]
    y = df["species"]
    return train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
