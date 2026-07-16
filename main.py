"""Point d'entrée CLI : train | evaluate | predict."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from iris_prediction.evaluate import evaluate  # noqa: E402
from iris_prediction.predict import predict    # noqa: E402
from iris_prediction.train import train        # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Prédiction d'espèces d'iris")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="Entraîner et sauvegarder le meilleur modèle")
    sub.add_parser("evaluate", help="Évaluer le modèle sur le jeu de test")
    p = sub.add_parser("predict", help="Prédire l'espèce d'une fleur")
    p.add_argument("--features", nargs=4, type=float, required=True,
                   metavar=("SEPAL_L", "SEPAL_W", "PETAL_L", "PETAL_W"))

    args = parser.parse_args()
    if args.command == "train":
        train()
        evaluate()
    elif args.command == "evaluate":
        evaluate()
    else:
        res = predict(args.features)
        print(f"Espèce prédite : {res['species']}")
        print(f"Probabilités   : {res['probabilities']}")


if __name__ == "__main__":
    main()
