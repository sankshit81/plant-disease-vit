"""
Main GUI entry point.
Handles Tkinter layout, user interactions, and experiment state.
All ML logic is delegated to the training/ and utils/ modules.
"""

import os
import tkinter as tk
from tkinter import Label, Button, Text, Scrollbar, END, filedialog
from tkinter import font as tkfont
from PIL import Image, ImageTk

from utils.preprocessing import load_categories, split_train_test
from utils.feature_extraction import (
    extract_densenet121_features,
    extract_vit_features,
    load_or_init_vit,
)
from utils.prediction import predict_image_vit, display_prediction
from utils.plotting import plot_comparative_bar_chart
from training.classical_models import (
    train_perceptron,
    train_nearest_centroid,
    train_knn_radius_combined,
)
from training.vit_models import train_vit_perceptron

# Ensure runtime directories exist
for d in ["model", "outputs", "graphs", "datasets"]:
    os.makedirs(d, exist_ok=True)


class MetricsTracker:
    """
    Lightweight accumulator for evaluation results.
    Replaces the external MetricsCalculator dependency.
    """
    def __init__(self):
        self.records = []

    def add_record(self, result_dict):
        self.records.append(result_dict)

    def get_dataframe(self):
        import pandas as pd
        if not self.records:
            return pd.DataFrame()
        df = pd.DataFrame(self.records)
        df = df.rename(columns={
            "algorithm": "Algorithm",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1_score": "F1-Score",
        })
        display_cols = ["Algorithm", "Accuracy", "Precision", "Recall", "F1-Score"]
        return df[[c for c in display_cols if c in df.columns]]

    def clear(self):
        self.records = []


class PlantDiseaseApp:
    def __init__(self, root):
        self.root = root
        self.root.geometry("1300x1200")
        self.root.title(
            "Transfer Learning with Vision Transformers for Accurate Plant Disease Diagnosis"
        )

        # Experiment state
        self.dataset_path = None
        self.categories = []
        self.features = None
        self.labels = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.current_model = None
        self.metrics_tracker = MetricsTracker()

        # Lazy-loaded heavy models
        self.densenet_base = None
        self.vit_model = None
        self.vit_processor = None

        self._setup_ui()

    # ------------------------------------------------------------------ #
    # GUI Setup
    # ------------------------------------------------------------------ #
    def _setup_ui(self):
        # Optional background image
        try:
            bg_image = Image.open("background.jpg")
            bg_image = bg_image.resize((1380, 730), Image.LANCZOS)
            self.bg_photo = ImageTk.PhotoImage(bg_image)
            bg_label = Label(self.root, image=self.bg_photo)
            bg_label.place(relwidth=1, relheight=1)
        except Exception:
            pass

        title_font = tkfont.Font(family="times", size=15, weight="bold")
        title = Label(
            self.root,
            text="Transfer Learning with Vision Transformers for Accurate "
                 "Plant Disease Diagnosis in Field Images",
            font=title_font,
        )
        title.place(x=300, y=5)

        btn_font = tkfont.Font(family="times", size=12, weight="bold")
        buttons = [
            ("Upload Dataset", self.upload_dataset, 100),
            ("DenseNet121 Feature Extraction", self.run_densenet_extraction, 150),
            ("Train Test Splitting", self.run_split, 200),
            ("Train Perceptron (DenseNet)", self.run_perceptron, 250),
            ("Train Nearest Centroid", self.run_nearest_centroid, 300),
            ("Train KNN + RadiusNeighbors", self.run_knn_radius, 350),
            ("ViT Feature Extraction", self.run_vit_extraction, 400),
            ("Train Perceptron (ViT)", self.run_vit_perceptron, 450),
            ("Upload Test Image & Predict", self.run_prediction, 500),
            ("Plot Comparative Graphs", self.plot_graphs, 550),
            ("Exit", self.close_app, 600),
        ]

        for text, command, y_pos in buttons:
            btn = Button(self.root, text=text, command=command, font=btn_font)
            btn.place(x=1000, y=y_pos)

        text_font = tkfont.Font(family="times", size=12, weight="bold")
        self.text = Text(self.root, height=22, width=80, font=text_font)
        scroll = Scrollbar(self.text)
        self.text.configure(yscrollcommand=scroll.set)
        self.text.place(x=150, y=100)

        self.root.config(bg="SkyBlue")

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def log(self, message):
        self.text.insert(END, message + "\n")
        self.text.see(END)
        self.root.update_idletasks()

    def clear_log(self):
        self.text.delete("1.0", END)

    # ------------------------------------------------------------------ #
    # Actions
    # ------------------------------------------------------------------ #
    def upload_dataset(self):
        self.clear_log()
        path = filedialog.askdirectory(initialdir=".")
        if not path:
            return
        self.dataset_path = path
        self.categories = load_categories(path)
        self.log(f"Dataset loaded from: {path}")
        self.log(f"Classes found ({len(self.categories)}): {self.categories}")

    def run_densenet_extraction(self):
        if not self.dataset_path:
            self.log("Error: Please upload a dataset first.")
            return
        self.clear_log()
        self.log("Extracting DenseNet121 features… (this may take a while)")

        if self.densenet_base is None:
            from tensorflow.keras.applications import DenseNet121

            self.densenet_base = DenseNet121(
                weights="imagenet", include_top=False, pooling="avg"
            )

        self.features, self.labels = extract_densenet121_features(
            data_folder=self.dataset_path,
            categories=self.categories,
            model=self.densenet_base,
        )
        self.log("DenseNet121 feature extraction completed.")
        self.log(f"Feature dimension: {self.features.shape}")

    def run_split(self):
        if self.features is None:
            self.log("Error: Please extract features first.")
            return
        self.clear_log()
        self.X_train, self.X_test, self.y_train, self.y_test = split_train_test(
            self.features, self.labels
        )
        self.log(f"Train size : {self.X_train.shape}")
        self.log(f"Test size  : {self.X_test.shape}")
        self.log(f"Train labels: {self.y_train.shape}")
        self.log(f"Test labels : {self.y_test.shape}")

    def run_perceptron(self):
        if self.X_train is None:
            self.log("Error: Please run train/test split first.")
            return
        self.clear_log()
        result, self.current_model = train_perceptron(
            self.X_train,
            self.y_train,
            self.X_test,
            self.y_test,
            self.categories,
            text_widget=self.text,
            plot_dir="graphs",
        )
        self.metrics_tracker.add_record(result)

    def run_nearest_centroid(self):
        if self.X_train is None:
            self.log("Error: Please run train/test split first.")
            return
        self.clear_log()
        result, self.current_model = train_nearest_centroid(
            self.X_train,
            self.y_train,
            self.X_test,
            self.y_test,
            self.categories,
            text_widget=self.text,
            plot_dir="graphs",
        )
        self.metrics_tracker.add_record(result)

    def run_knn_radius(self):
        if self.X_train is None:
            self.log("Error: Please run train/test split first.")
            return
        self.clear_log()
        result, self.current_model = train_knn_radius_combined(
            self.X_train,
            self.y_train,
            self.X_test,
            self.y_test,
            self.categories,
            text_widget=self.text,
            plot_dir="graphs",
        )
        self.metrics_tracker.add_record(result)

    def run_vit_extraction(self):
        if not self.dataset_path:
            self.log("Error: Please upload a dataset first.")
            return
        self.clear_log()
        self.log("Extracting ViT features… (this may take a while)")

        if self.vit_model is None or self.vit_processor is None:
            self.vit_model, self.vit_processor = load_or_init_vit()

        self.features, self.labels = extract_vit_features(
            data_folder=self.dataset_path,
            categories=self.categories,
            model=self.vit_model,
            processor=self.vit_processor,
        )
        self.log("ViT feature extraction completed.")
        self.log(f"Feature dimension: {self.features.shape}")
        # Feature space changed — invalidate prior split
        self.X_train = self.X_test = self.y_train = self.y_test = None

    def run_vit_perceptron(self):
        if self.features is None:
            self.log("Error: Please extract ViT features first.")
            return
        self.clear_log()
        result, self.current_model = train_vit_perceptron(
            self.features,
            self.labels,
            self.categories,
            text_widget=self.text,
            plot_dir="graphs",
        )
        self.metrics_tracker.add_record(result)

    def run_prediction(self):
        if self.current_model is None:
            self.log("Error: Please train a model first.")
            return
        if self.vit_model is None or self.vit_processor is None:
            self.log("ViT model not loaded. Loading now…")
            self.vit_model, self.vit_processor = load_or_init_vit()

        img_path = filedialog.askopenfilename(initialdir="testImages")
        if not img_path:
            return

        try:
            pred_idx, class_name = predict_image_vit(
                img_path=img_path,
                model=self.current_model,
                processor=self.vit_processor,
                vit_model=self.vit_model,
                categories=self.categories,
            )
            self.log(f"Predicted: {class_name} (class index {pred_idx})")
            display_prediction(img_path, class_name)
        except Exception as e:
            self.log(f"Prediction error: {e}")

    def plot_graphs(self):
        self.clear_log()
        df = self.metrics_tracker.get_dataframe()
        if df.empty:
            self.log("No evaluation records found. Train some models first.")
            return

        self.log("\nClassifier Performance Summary:\n")
        self.log(df.round(3).to_string(index=False))
        plot_comparative_bar_chart(
            df, save_path="graphs/comparative_metrics.png", show=True
        )

    def close_app(self):
        self.root.destroy()


def main():
    root = tk.Tk()
    app = PlantDiseaseApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()