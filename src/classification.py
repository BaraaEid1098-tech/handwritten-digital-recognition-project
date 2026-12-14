"""Stage 4: train classifiers using the team's MNIST PCA features."""
import argparse
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import joblib
import sklearn
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB


def train_classifiers(base_dir=None, features_path=None):
    base_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
    features_path = Path(features_path) if features_path is not None else base_dir / 'Dataset' / 'features_mnist.npz'
    with np.load(features_path, allow_pickle=False) as data:
        X_train = data['X_train_pca']
        X_test = data['X_test_pca']
        y_train = data['y_train'].ravel()
        y_test = data['y_test'].ravel()
    print('Training features:', X_train.shape, 'Test features:', X_test.shape, flush=True)
    models = {
        'knn': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        'svm': SVC(kernel='rbf', C=1.0, gamma='scale', cache_size=512),
        'naive_bayes': GaussianNB(),
    }
    output_dir = base_dir / 'Models'
    output_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / 'Dataset').mkdir(parents=True, exist_ok=True)
    predictions = {'y_test': y_test}
    timings = {}
    for name, model in models.items():
        print('Training', name, '...', flush=True)
        start = perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = perf_counter() - start
        print('Predicting with', name, '...', flush=True)
        start = perf_counter()
        y_pred = model.predict(X_test)
        predict_seconds = perf_counter() - start
        predictions['y_pred_' + name] = y_pred
        joblib.dump(model, output_dir / (name + '.pkl'), compress=3)
        assert y_pred.shape == y_test.shape and np.isin(y_pred, np.arange(10)).all()
        timings[name] = {'fit_seconds': fit_seconds, 'predict_seconds': predict_seconds}
        print(f'{name}: {len(y_pred)} predictions; fit={fit_seconds:.2f}s, predict={predict_seconds:.2f}s', flush=True)
    np.savez_compressed(base_dir / 'Dataset' / 'classification_predictions.npz', **predictions)
    with open(output_dir / 'classification_run.json', 'w') as f:
        json.dump({'training_shape': list(X_train.shape), 'test_shape': list(X_test.shape), 'scikit_learn': sklearn.__version__, 'numpy': np.__version__, 'joblib': joblib.__version__, 'timings': timings}, f, indent=2)
    print('Saved all models and test predictions.', flush=True)
    return predictions


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', type=Path, help='Optional path to the existing feature archive')
    args = parser.parse_args()
    train_classifiers(features_path=args.features)
