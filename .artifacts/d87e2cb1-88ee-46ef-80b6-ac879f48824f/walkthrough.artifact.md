# Walkthrough - Feature Extraction Pipeline

Completed Step 3 (Feature Extraction & PCA) for the Handwritten Digital Recognition project.

## Changes

### [Component Name] Feature Extraction

#### [NEW] [feature_extraction.py](file:///E:/handwritten-digital-recognition-project/src/feature_extraction.py)
- Loads preprocessed MNIST data from `Dataset/processed_mnist.npz`.
- Extracts raw flattened pixel features (784 dimensions).
- Applies **Principal Component Analysis (PCA)** to reduce dimensionality from 784 down to **100 components**, retaining **91.46%** of total variance.
- Saves processed features into `Dataset/features_mnist.npz` and the fitted PCA model into `Dataset/pca_model.pkl`.

#### [NEW] [features_mnist.npz](file:///E:/handwritten-digital-recognition-project/Dataset/features_mnist.npz)
- Packed NumPy archive containing:
  - `X_train_pca` (60000, 100)
  - `X_test_pca` (10000, 100)
  - `X_train_flat` (60000, 784)
  - `X_test_flat` (10000, 784)
  - `y_train` (60000,)
  - `y_test` (10000,)

---

## Team Handoff & Next Steps (Classification Team: Moamen & Bakr)

> [!IMPORTANT]
> ### How to load features for Classification:
> ```python
> import numpy as np
>
> data = np.load('Dataset/features_mnist.npz')
> X_train = data['X_train_pca']  # Shape: (60000, 100)
> X_test = data['X_test_pca']    # Shape: (10000, 100)
> y_train = data['y_train']
> y_test = data['y_test']
> ```
>
> ### Classification Tasks:
> 1. Train **K-Nearest Neighbors (KNN)**.
> 2. Train **Support Vector Machine (SVM)**.
> 3. Train **Naive Bayes**.
> 4. Evaluate models on `X_test` and pass predicted labels / trained models to Yousef for Evaluation (Step 5).
