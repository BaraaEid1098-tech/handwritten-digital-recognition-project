# Handwritten Digit Recognition (MNIST)

Pattern Recognition project for classifying handwritten digits (0-9) on the MNIST dataset.

## Pipeline Stages

1. **Dataset Collection**: MNIST dataset (`Dataset/mnist.npz`, 60,000 train and 10,000 test images, 28x28 grayscale).
2. **Preprocessing**: Image resizing (28x28) and pixel normalization to `[0, 1]` (`Notebooks/dataset_preprocessing.ipynb`, `src/preprocessing.py`), saved to `Dataset/processed_mnist.npz`.
3. **Feature Extraction**: Flattened pixel features (784) reduced with PCA to 100 components (`src/feature_extraction.py`), saved to `Dataset/features_mnist.npz`.
4. **Classification**: KNN (`K=5`), SVM (`RBF`), and Gaussian Naive Bayes (`src/classification.py`), saved in `Models/` with test predictions in `Dataset/classification_predictions.npz`.
5. **Evaluation**: Accuracy, Precision, Recall, and Confusion Matrices (`src/evaluation.py`), saved in `Reports/`.

## Evaluation Summary (10,000 Test Images)

| Classifier | Correct | Accuracy | Precision | Recall |
| --- | :---: | :---: | :---: | :---: |
| KNN | 9,727 / 10,000 | 97.27% | 97.29% | 97.24% |
| SVM (RBF) | 9,842 / 10,000 | 98.42% | 98.42% | 98.41% |
| Naive Bayes | 8,784 / 10,000 | 87.84% | 87.97% | 87.77% |

## Usage

Run the evaluation stage:

```bash
python src/evaluation.py
```

Or run any stage from `main.py`:

```bash
python main.py --stage evaluation
python main.py --stage all
```

Run tests:

```bash
python tests/test_classification.py
python tests/test_evaluation.py
```
