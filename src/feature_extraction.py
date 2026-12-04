import numpy as np
import os
from pathlib import Path
from sklearn.decomposition import PCA
import joblib

def extract_features():
    print("==========================================")
    print("STEP 3: FEATURE EXTRACTION (Pixel & PCA)")
    print("==========================================")
    
    # Paths
    base_dir = Path(__file__).resolve().parent.parent
    dataset_path = base_dir / "Dataset" / "processed_mnist.npz"
    output_dataset_path = base_dir / "Dataset" / "features_mnist.npz"
    model_output_path = base_dir / "Dataset" / "pca_model.pkl"
    
    if not dataset_path.exists():
        raise FileNotFoundError(f"Processed dataset not found at {dataset_path}. Please run preprocessing first.")
    
    print(f"Loading processed dataset from: {dataset_path}")
    data = np.load(dataset_path)
    
    X_train_flat = data['X_train_flat']
    X_test_flat = data['X_test_flat']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print(f"Original Flattened Training Shape: {X_train_flat.shape}")
    print(f"Original Flattened Testing Shape: {X_test_flat.shape}")
    
    # 1. Pixel Features (Raw Flattened Pixels)
    # Already 784 dimensions (28x28)
    
    # 2. PCA Feature Extraction (Dimensionality Reduction)
    # Retaining 95% of the variance or setting n_components=100
    n_components = 100
    print(f"\nApplying PCA to reduce dimensions from 784 to {n_components} components...")
    
    pca = PCA(n_components=n_components, random_state=42)
    X_train_pca = pca.fit_transform(X_train_flat)
    X_test_pca = pca.transform(X_test_flat)
    
    explained_variance = np.sum(pca.explained_variance_ratio_) * 100
    print(f"PCA Transformation Completed Successfully!")
    print(f"Explained Variance Retained: {explained_variance:.2f}%")
    print(f"New Training Feature Shape: {X_train_pca.shape}")
    print(f"New Testing Feature Shape: {X_test_pca.shape}")
    
    # Save extracted features
    output_dataset_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dataset_path,
        X_train_pca=X_train_pca,
        X_test_pca=X_test_pca,
        X_train_flat=X_train_flat,
        X_test_flat=X_test_flat,
        y_train=y_train,
        y_test=y_test
    )
    
    # Save PCA model for inference/testing if needed
    joblib.dump(pca, model_output_path)
    
    print(f"\n[SUCCESS] Features saved to: {output_dataset_path}")
    print(f"[SUCCESS] PCA model saved to: {model_output_path}")
    
    # Handoff Report for Classification Team (Moamen & Bakr)
    print("\n" + "="*42)
    print("HANDOFF REPORT FOR CLASSIFICATION TEAM:")
    print("="*42)
    print("1. Load features using: data = np.load('Dataset/features_mnist.npz')")
    print("2. Available arrays:")
    print("   - X_train_pca, X_test_pca (Shape: (60000, 100) and (10000, 100) -> Recommended for SVM/KNN/Naive Bayes)")
    print("   - X_train_flat, X_test_flat (Shape: (60000, 784) and (10000, 784) -> Raw pixel features)")
    print("   - y_train, y_test (Labels)")
    print("3. Next Step for Classification Team:")
    print("   - Train KNN, SVM, and Naive Bayes classifiers using X_train_pca & y_train.")
    print("   - Evaluate on X_test_pca & y_test.")
    print("   - Pass predictions and trained models to Yousef for Evaluation (Step 5).")
    print("="*42)

if __name__ == "__main__":
    extract_features()
