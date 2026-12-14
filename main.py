import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from preprocessing import preprocess_dataset
from feature_extraction import extract_features
from classification import train_classifiers
from evaluation import evaluate_models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["preprocessing", "features", "classification", "evaluation", "all"],
        default="evaluation",
    )
    args = parser.parse_args()

    if args.stage in ("preprocessing", "all"):
        preprocess_dataset()
    if args.stage in ("features", "all"):
        extract_features()
    if args.stage in ("classification", "all"):
        train_classifiers()
    if args.stage in ("evaluation", "all"):
        evaluate_models()


if __name__ == "__main__":
    main()
