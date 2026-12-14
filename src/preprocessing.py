from pathlib import Path
import numpy as np
from PIL import Image


def resize_images(images, target_size=(28, 28)):
    if images.shape[1:] == target_size:
        return images

    width, height = target_size[1], target_size[0]
    resized = np.empty((images.shape[0], height, width), dtype=images.dtype)
    for i, img in enumerate(images):
        resized[i] = np.asarray(Image.fromarray(img).resize((width, height)), dtype=images.dtype)
    return resized


def preprocess_dataset(base_dir=None, target_size=(28, 28)):
    base_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
    input_path = base_dir / "Dataset" / "mnist.npz"
    output_path = base_dir / "Dataset" / "processed_mnist.npz"

    with np.load(input_path, allow_pickle=False) as data:
        x_train = data["x_train"]
        y_train = data["y_train"]
        x_test = data["x_test"]
        y_test = data["y_test"]

    x_train = resize_images(x_train, target_size)
    x_test = resize_images(x_test, target_size)

    X_train_images = x_train.astype("float32") / 255.0
    X_test_images = x_test.astype("float32") / 255.0

    flat_size = target_size[0] * target_size[1]
    X_train_flat = X_train_images.reshape(X_train_images.shape[0], flat_size)
    X_test_flat = X_test_images.reshape(X_test_images.shape[0], flat_size)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        X_train_images=X_train_images,
        X_test_images=X_test_images,
        X_train_flat=X_train_flat,
        X_test_flat=X_test_flat,
        y_train=y_train,
        y_test=y_test,
    )
    print(f"Preprocessed dataset saved to {output_path}")


if __name__ == "__main__":
    preprocess_dataset()
