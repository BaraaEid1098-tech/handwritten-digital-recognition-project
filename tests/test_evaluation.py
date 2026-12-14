from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from classification import train_classifiers
from evaluation import evaluate_models


def test_evaluation():
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X / 16.0, y, test_size=0.2, random_state=42, stratify=y
    )
    pca = PCA(n_components=32, random_state=42)
    X_train = pca.fit_transform(X_train)
    X_test = pca.transform(X_test)

    with TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "Dataset").mkdir()
        np.savez_compressed(
            root / "Dataset" / "features_mnist.npz",
            X_train_pca=X_train,
            X_test_pca=X_test,
            y_train=y_train,
            y_test=y_test,
        )
        train_classifiers(root)
        results = evaluate_models(root)

        for name in ("knn", "svm", "naive_bayes"):
            assert 0.0 <= results[name]["accuracy"] <= 1.0
            assert 0.0 <= results[name]["precision"] <= 1.0
            assert 0.0 <= results[name]["recall"] <= 1.0
            assert results[name]["confusion_matrix"].shape == (10, 10)
            assert results[name]["confusion_matrix"].sum() == len(y_test)

        for fname in ("model_comparison.png", "confusion_matrices_all.png", "Evaluation_Report.pdf"):
            assert (root / "Reports" / fname).exists()

    print("All evaluation smoke tests passed.")


if __name__ == "__main__":
    test_evaluation()
