# 🌸 Prédiction d'espèces d'iris

Projet de Machine Learning complet sur le dataset **Iris** (150 fleurs, 3 espèces :
*setosa*, *versicolor*, *virginica*), avec une architecture propre et modulaire.

## Structure

```
iris-prediction/
├── main.py                  # CLI : train / evaluate / predict
├── requirements.txt
├── Makefile                 # raccourcis (make train, make test…)
├── src/iris_prediction/
│   ├── config.py            # chemins et paramètres
│   ├── data.py              # chargement + split stratifié
│   ├── models.py            # pipelines candidats (LogReg, KNN, SVM, RF)
│   ├── train.py             # validation croisée + sauvegarde du meilleur
│   ├── evaluate.py          # métriques + matrice de confusion
│   └── predict.py           # prédiction sur nouvelles données
├── tests/                   # tests pytest
├── models/                  # modèle entraîné (.joblib)
└── reports/                 # metrics.json + figures/
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation

```bash
python main.py train             # compare les modèles, garde le meilleur, évalue
python main.py evaluate          # rapport de classification + matrice de confusion
python main.py predict --features 5.1 3.5 1.4 0.2
```

Ordre des features : longueur sépale, largeur sépale, longueur pétale, largeur pétale (cm).

## Tests

```bash
python -m pytest -v
```

## Méthode

1. Split 80/20 stratifié (`random_state=42`).
2. 4 modèles comparés par validation croisée à 5 plis (StandardScaler inclus dans les pipelines).
3. Le meilleur est ré-entraîné sur tout le train, sauvegardé avec `joblib`.
4. Évaluation sur le test : accuracy, F1 macro, matrice de confusion.

Résultats attendus : ~95–100 % d'accuracy.

## Pistes d'amélioration

- Recherche d'hyperparamètres (`GridSearchCV`)
- API FastAPI ou interface Streamlit
- Notebook d'exploration (EDA)
