"""
Dataset discovery and reproducible train/test splitting.
"""

import os
import numpy as np
from sklearn.model_selection import train_test_split


def load_categories(data_folder):
    """
    Return a sorted list of class folder names inside *data_folder*.
    """
    categories = [
        d
        for d in os.listdir(data_folder)
        if os.path.isdir(os.path.join(data_folder, d))
    ]
    categories.sort()
    return categories


def enumerate_images(data_folder, categories):
    """
    Yield (image_path, class_label, class_name) tuples for every valid image.
    """
    for class_label, class_name in enumerate(categories):
        class_folder = os.path.join(data_folder, class_name)
        if not os.path.isdir(class_folder):
            continue
        for img_file in os.listdir(class_folder):
            if img_file.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif")
            ):
                yield os.path.join(class_folder, img_file), class_label, class_name


def split_train_test(
    X, Y, test_size=0.2, random_state=42, cache_dir="model", prefix="split"
):
    """
    Train/test split with optional caching of shuffled indices so the
    same split can be reproduced across runs.
    """
    indices_file = os.path.join(cache_dir, f"{prefix}_shuffled_indices.npy")

    X = np.array(X) if not isinstance(X, np.ndarray) else X
    Y = np.array(Y) if not isinstance(Y, np.ndarray) else Y

    if os.path.exists(indices_file):
        indices = np.load(indices_file)
        X_shuffled = X[indices]
        Y_shuffled = Y[indices]
    else:
        indices = np.arange(X.shape[0])
        np.random.shuffle(indices)
        os.makedirs(cache_dir, exist_ok=True)
        np.save(indices_file, indices)
        X_shuffled = X[indices]
        Y_shuffled = Y[indices]

    return train_test_split(
        X_shuffled, Y_shuffled, test_size=test_size, random_state=random_state
    )