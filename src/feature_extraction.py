import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
import joblib

def extract_features():
    # Load processed mnist data
    base_dir = Path(__file__).resolve().parent.parent
    data = np.load(base_dir / "Dataset" / "processed_mnist.npz")
    
    X_train_flat = data['X_train_flat']
    X_test_flat = data['X_test_flat']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print("Data loaded. Applying PCA...")
    
    # Apply PCA (reducing dimensions from 784 to 100)
    pca = PCA(n_components=100, random_state=42)
    X_train_pca = pca.fit_transform(X_train_flat)
    X_test_pca = pca.transform(X_test_flat)
    
    print(f"Explained variance: {np.sum(pca.explained_variance_ratio_) * 100:.2f}%")
    
    # Save features and model
    output_path = base_dir / "Dataset" / "features_mnist.npz"
    np.savez_compressed(
        output_path,
        X_train_pca=X_train_pca,
        X_test_pca=X_test_pca,
        X_train_flat=X_train_flat,
        X_test_flat=X_test_flat,
        y_train=y_train,
        y_test=y_test
    )
    
    joblib.dump(pca, base_dir / "Dataset" / "pca_model.pkl")
    print(f"Features saved successfully to {output_path}")

if __name__ == "__main__":
    extract_features()
