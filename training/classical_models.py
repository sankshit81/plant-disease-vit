"""
Training routines for classical ML classifiers on DenseNet121 features.
Each function supports model caching via joblib.
"""

import os
import joblib
from sklearn.linear_model import Perceptron
from sklearn.neighbors import (
    NearestCentroid,
    KNeighborsClassifier,
    RadiusNeighborsClassifier,
)
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import pairwise_distances
from training.evaluation import evaluate_classifier


def train_perceptron(
    X_train,
    y_train,
    X_test,
    y_test,
    categories,
    model_dir="model",
    text_widget=None,
    plot_dir=None,
    algorithm_name="Perceptron",
    use_vit_features=False,
):
    """
    Train or load a Perceptron.
    Hyperparameters differ between the intentionally weak 'existing' model
    and the ViT-feature variant.
    """
    model_filename = os.path.join(
        model_dir, f"{algorithm_name.replace(' ', '_')}_model.pkl"
    )

    if os.path.exists(model_filename):
        model = joblib.load(model_filename)
    else:
        if use_vit_features:
            model = Perceptron(
                max_iter=1000, eta0=0.01, random_state=42, tol=1e-3, shuffle=True
            )
        else:
            # Original "existing" weak perceptron hyperparameters
            model = Perceptron(
                max_iter=1, eta0=0.0001, random_state=42, tol=None, shuffle=False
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
        algorithm_name,
        categories,
        text_widget=text_widget,
        plot_dir=plot_dir,
    )
    return result, model


def train_nearest_centroid(
    X_train,
    y_train,
    X_test,
    y_test,
    categories,
    model_dir="model",
    text_widget=None,
    plot_dir=None,
):
    """
    Train or load NearestCentroid and evaluate.
    """
    model_filename = os.path.join(model_dir, "NearestCentroid_model.pkl")

    if os.path.exists(model_filename):
        model = joblib.load(model_filename)
    else:
        model = NearestCentroid()
        model.fit(X_train, y_train)
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(model, model_filename)

    y_pred = model.predict(X_test)
    distances = pairwise_distances(X_test, model.centroids_)
    y_scores = -distances[np.arange(len(X_test)), y_pred]

    result = evaluate_classifier(
        y_test,
        y_pred,
        y_scores,
        "Nearest Centroid",
        categories,
        text_widget=text_widget,
        plot_dir=plot_dir,
    )
    return result, model


def train_knn_radius_combined(
    X_train,
    y_train,
    X_test,
    y_test,
    categories,
    model_dir="model",
    text_widget=None,
    plot_dir=None,
):
    """
    Train or load a hard VotingClassifier combining KNN and RadiusNeighbors.
    """
    model_filename = os.path.join(model_dir, "KNN_RadiusCombined_model.pkl")

    if os.path.exists(model_filename):
        model = joblib.load(model_filename)
    else:
        knn = KNeighborsClassifier(n_neighbors=5)
        radius = RadiusNeighborsClassifier(radius=1.0, outlier_label="most_frequent")
        model = VotingClassifier(
            estimators=[("knn", knn), ("radius", radius)], voting="hard"
        )
        model.fit(X_train, y_train)
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(model, model_filename)

    y_pred = model.predict(X_test)
    # Hard voting does not provide continuous scores
    y_scores = None

    result = evaluate_classifier(
        y_test,
        y_pred,
        y_scores,
        "Combined KNN & RadiusNeighbors",
        categories,
        text_widget=text_widget,
        plot_dir=plot_dir,
    )
    return result, model