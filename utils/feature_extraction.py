"""
Transfer-learning feature extraction using DenseNet121 and Vision Transformer (ViT).
All extractors support on-disk caching to avoid redundant computation.
"""

import os
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from transformers import ViTModel, ViTImageProcessor
import torch


def extract_densenet121_features(
    data_folder,
    categories,
    cache_dir="model",
    target_size=(128, 128),
    model=None,
):
    """
    Extract DenseNet121 (ImageNet) pooled features for every image.
    Cached as *.npy files.
    """
    cache_x = os.path.join(cache_dir, "X_densenet.npy")
    cache_y = os.path.join(cache_dir, "Y_densenet.npy")

    if os.path.exists(cache_x) and os.path.exists(cache_y):
        return np.load(cache_x), np.load(cache_y)

    if model is None:
        from tensorflow.keras.applications import DenseNet121

        model = DenseNet121(weights="imagenet", include_top=False, pooling="avg")

    X, Y = [], []
    for class_label, class_name in enumerate(categories):
        class_folder = os.path.join(data_folder, class_name)
        for img_file in os.listdir(class_folder):
            if img_file.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif")
            ):
                img_path = os.path.join(class_folder, img_file)
                img = image.load_img(img_path, target_size=target_size)
                x = image.img_to_array(img)
                x = np.expand_dims(x, axis=0)
                x = densenet_preprocess(x)
                features = model.predict(x, verbose=0)
                X.append(np.squeeze(features))
                Y.append(class_label)

    X = np.array(X)
    Y = np.array(Y)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(cache_x, X)
    np.save(cache_y, Y)
    return X, Y


def extract_vit_features(
    data_folder,
    categories,
    cache_dir="model",
    target_size=(128, 128),
    model=None,
    processor=None,
):
    """
    Extract ViT CLS-token features for every image.
    Cached as compressed *.npz files.
    """
    cache_x = os.path.join(cache_dir, "X_vit.npz")
    cache_y = os.path.join(cache_dir, "Y_vit.npz")

    if os.path.exists(cache_x) and os.path.exists(cache_y):
        data = np.load(cache_x)
        labels = np.load(cache_y)
        return data["X"], labels["Y"]

    if model is None or processor is None:
        model_name = "google/vit-base-patch16-224-in21k"
        processor = ViTImageProcessor.from_pretrained(model_name)
        model = ViTModel.from_pretrained(model_name)

    X, Y = [], []
    for class_label, class_name in enumerate(categories):
        class_folder = os.path.join(data_folder, class_name)
        for img_file in os.listdir(class_folder):
            if img_file.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif")
            ):
                img_path = os.path.join(class_folder, img_file)
                img = image.load_img(img_path, target_size=target_size)
                img_array = image.img_to_array(img).astype(np.float32)
                img_array = np.expand_dims(img_array, axis=0)

                inputs = processor(img_array, return_tensors="pt")
                with torch.no_grad():
                    outputs = model(**inputs)
                features = outputs.last_hidden_state[:, 0, :].numpy()
                X.append(features.squeeze())
                Y.append(class_label)

    X = np.array(X)
    Y = np.array(Y)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(cache_x, X=X)
    np.savez_compressed(cache_y, Y=Y)
    return X, Y


def load_or_init_vit(model_dir="model"):
    """
    Load a cached ViT model/processor or download from HuggingFace
    and persist it locally for offline reuse.
    """
    vit_model_folder = os.path.join(model_dir, "vit_model")
    if os.path.exists(vit_model_folder):
        model = ViTModel.from_pretrained(vit_model_folder)
        processor = ViTImageProcessor.from_pretrained(vit_model_folder)
    else:
        model_name = "google/vit-base-patch16-224-in21k"
        model = ViTModel.from_pretrained(model_name)
        processor = ViTImageProcessor.from_pretrained(model_name)
        os.makedirs(vit_model_folder, exist_ok=True)
        model.save_pretrained(vit_model_folder)
        processor.save_pretrained(vit_model_folder)
    return model, processor