# Implementation Plan - Feature Extraction, Classification & Evaluation Pipeline

Implement the remaining stages of the Handwritten Digital Recognition project (Steps 3, 4, and 5) following the completed Dataset Collection and Preprocessing steps.

## User Review Required

> [!IMPORTANT]
> This plan covers:
> 1. **Step 3: Feature Extraction** using Flattened Pixel Features and Dimensionality Reduction (PCA).
> 2. **Step 4: Classification** using multiple machine learning algorithms: K-Nearest Neighbors (KNN), Support Vector Machine (SVM), and Naive Bayes (GaussianNB / MultinomialNB).
> 3. **Step 5: Evaluation** computing Accuracy, Precision, Recall, Confusion Matrices, and comparative performance reporting.

## Open Questions

- None. The processed dataset (`Dataset/processed_mnist.npz`) is already available with normalized images and flattened representations (`X_train_flat`, `X_test_flat`, `y_train`, `y_test`).

## Proposed Changes

We will create Jupyter notebooks and/or Python scripts in the `Notebooks/` and `src/` directories to organize the remaining pipeline steps cleanly.

### [Component Name] Feature Extraction & Modeling

#### [NEW] [feature_extraction_and_pca.ipynb](file:///E:/handwritten-digital-recognition-project/Notebooks/feature_extraction_and_pca.ipynb)
- Load `Dataset/processed_mnist.npz`.
- Apply PCA (Principal Component Analysis) for dimensionality reduction (e.g., reducing 784 pixel features to 50–150 components while retaining high variance).
- Save PCA-transformed datasets for classifiers.

#### [NEW] [classification_models.ipynb](file:///E:/handwritten-digital-recognition-project/Notebooks/classification_models.ipynb)
- Train and evaluate classifiers:
  - **K-Nearest Neighbors (KNN)**
  - **Support Vector Machine (SVM)**
  - **Naive Bayes**
- Evaluate models using training and testing sets.

#### [NEW] [evaluation_and_metrics.ipynb](file:///E:/handwritten-digital-recognition-project/Notebooks/evaluation_and_metrics.ipynb)
- Compute Accuracy, Precision, Recall, F1-Score, and Confusion Matrices for each classifier.
- Generate comparative visualization charts and evaluation reports in `Reports/`.

## Verification Plan

### Automated Tests
- Run validation script or notebook cells checking shape matching, model convergence, and metric calculation without errors.

### Manual Verification
- Review generated metrics and confusion matrix plots to ensure accurate classification results across all 10 digits (0-9).
