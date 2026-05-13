"""
Single-image prediction pipeline using ViT feature extraction + trained classifier.
"""

import cv2
import numpy as np
from tensorflow.keras.preprocessing import image
import torch


def predict_image_vit(
    img_path, model, processor, vit_model, categories, target_size=(128, 128)
):
    """
    Run inference on a single image.
    Returns (predicted_index, predicted_class_name).
    """
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img).astype(np.float32)
    img_array = np.expand_dims(img_array, axis=0)

    inputs = processor(img_array, return_tensors="pt")
    with torch.no_grad():
        outputs = vit_model(**inputs)

    features = outputs.last_hidden_state[:, 0, :].numpy()
    preds = model.predict(features)
    pred_idx = int(preds[0]) if isinstance(preds, (list, np.ndarray)) else int(preds)
    class_name = categories[pred_idx]
    return pred_idx, class_name


def display_prediction(img_path, class_name, window_title="Prediction"):
    """
    OpenCV display with prediction text overlay.
    """
    img_cv = cv2.imread(img_path)
    if img_cv is None:
        return
    img_cv = cv2.resize(img_cv, (800, 400))
    text = f"Output Classified as: {class_name}"
    cv2.putText(
        img_cv, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
    )
    cv2.imshow(window_title, img_cv)
    cv2.waitKey(0)
    cv2.destroyAllWindows()