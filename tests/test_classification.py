"""Small end-to-end test using scikit-learn's separate digits dataset."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import joblib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from classification import train_classifiers


def test_classification():
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X / 16.0, y, test_size=0.2, random_state=42, stratify=y)
    pca = PCA(n_components=32, random_state=42)
    X_train = pca.fit_transform(X_train)
    X_test = pca.transform(X_test)
    with TemporaryDirectory() as folder:
        root = Path(folder)
        (root / 'Dataset').mkdir()
        np.savez_compressed(root / 'Dataset' / 'features_mnist.npz',
                            X_train_pca=X_train, X_test_pca=X_test,
                            y_train=y_train, y_test=y_test)
        train_classifiers(root)
        with np.load(root / 'Dataset' / 'classification_predictions.npz') as results:
            assert np.array_equal(results['y_test'], y_test)
            for name in ('knn', 'svm', 'naive_bayes'):
                model = joblib.load(root / 'Models' / (name + '.pkl'))
                assert np.array_equal(model.predict(X_test), results['y_pred_' + name])
    print('All smoke tests passed.')


if __name__ == '__main__':
    test_classification()
