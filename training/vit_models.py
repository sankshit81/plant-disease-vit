"""
Training routines specific to Vision Transformer features.
"""

import os
import joblib
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from training.evaluation import evaluate_classifier


def train_vit_perceptron(
    X,
    Y,
    categories,
    model_dir="model",
    text_widget=None,
    plot_dir=None,
    test_size=0.2,
    random_state=42,
):
    """
    Train a Perceptron on ViT-extracted features.
    Performs its own stratified train/test split to match original behavior.
    """
    model_filename = os.path.join(model_dir, "Perceptron_ViT_model.pkl")

    # Preserve original stratified split behavior
    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=test_size, random_state=random_state, stratify=Y
    )

    if os.path.exists(model_filename):
        model = joblib.load(model_filename)
    else:
        model = Perceptron(
            max_iter=1000, eta0=0.01, random_state=42, tol=1e-3, shuffle=True
        )
        model.fit(X_train, y_train)
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(model, model_filename, compress=5)

    y_pred = model.predict(X_test)
    try:
        y_scores = model.decision_function(X_test)
    except Exception:
        y_scores = None

    result = evaluate_classifier(
        y_test,
        y_pred,
        y_scores,
        "Perceptron ViT",
        categories,
        text_widget=text_widget,
        plot_dir=plot_dir,
    )
    return result, model