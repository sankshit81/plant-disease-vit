# 🌿 Transfer Learning with Vision Transformers for Accurate Plant Disease Diagnosis

**Undergraduate AI/ML + Computer Vision Research Project — DenseNet121 & ViT Feature Extraction with Classical ML Classifiers**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research-success.svg)](https://github.com)
[![Framework](https://img.shields.io/badge/Framework-TensorFlow%20%7C%20PyTorch-orange.svg)](https://tensorflow.org/)
[![GUI](https://img.shields.io/badge/GUI-Tkinter-blue.svg)](https://docs.python.org/3/library/tkinter.html)
[![Model](https://img.shields.io/badge/Model-DenseNet121%20%7C%20ViT-yellow.svg)](https://huggingface.co/google/vit-base-patch16-224-in21k)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Feature Extraction Pipeline](#feature-extraction-pipeline)
- [Model & Training](#model--training)
- [Evaluation & Metrics](#evaluation--metrics)
- [Comparison with End-to-End Deep Learning](#comparison-with-end-to-end-deep-learning)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

---

## 🎯 Overview

This project is an **undergraduate research prototype** exploring transfer-learning feature extraction for plant disease classification in field images. Rather than training massive CNNs from scratch, it leverages **pre-trained DenseNet121 (ImageNet)** and **Vision Transformer (ViT)** models as fixed feature extractors, then trains lightweight classical ML classifiers on top — making it feasible to run on modest hardware while achieving strong accuracy.

The system is designed as an **experimental computer vision pipeline** with a Tkinter GUI for interactive dataset loading, feature extraction, model training, and single-image prediction. All heavy computation (feature caching, model persistence, reproducible splits) is handled transparently so the research workflow stays focused on comparison and evaluation.

**Task:** Multi-class image classification (plant disease diagnosis)  
**Interface:** Tkinter Desktop GUI with real-time training logs and matplotlib visualizations  
**Transfer Learning Backbones:** DenseNet121, ViT-Base/16  
**Classical Classifiers:** Perceptron, Nearest Centroid, KNN + RadiusNeighbors Voting  

---

## ✨ Features

### **Transfer Learning Feature Extraction**
- 🧠 **DenseNet121 (ImageNet)** — pooled 1024-D features extracted via Keras Applications
- 🤖 **Vision Transformer (ViT-Base/16)** — CLS-token 768-D features extracted via HuggingFace Transformers
- 💾 **On-disk caching** — extracted features and trained models are serialized so experiments are reproducible and reruns are instant
- 🔄 **Reproducible train/test splits** — shuffled indices cached to `model/` so the same split is used across sessions

### **Classical ML Comparative Evaluation**
- ⚡ **Perceptron** — linear baseline with configurable hyperparameters
- 🎯 **Nearest Centroid** — distance-based prototype classifier
- 🔗 **KNN + RadiusNeighbors Voting** — hard ensemble of neighborhood-based classifiers
- 📊 **Unified evaluation** — accuracy, precision, recall, F1, sensitivity, specificity, ROC-AUC, and confusion matrices for every model

### **Interactive GUI (Tkinter)**
- 🖥️ **One-click pipeline** — upload dataset → extract features → train → evaluate → predict
- 📜 **Real-time log console** — Text widget streams training progress, metrics, and classification reports
- 📈 **Auto-generated plots** — confusion matrices, ROC curves (binary & multi-class), and comparative bar charts
- 🖼️ **Single-image prediction** — upload a test image, run ViT inference, and view the classified result via OpenCV overlay
- 💾 **Model persistence** — joblib-serialized classifiers auto-saved to `model/`

### **Research-Oriented Workflow**
- 🧪 **Experimental by design** — easy to swap feature extractors, add classifiers, or test on subsets
- 🔍 **Comparative analysis** — side-by-side bar charts of all trained models
- 📝 **Classification reports** — per-class precision/recall/F1 printed directly in the GUI
- 🎨 **Matplotlib + Seaborn** — publication-quality heatmaps and ROC curves

---

## 🏗️ System Architecture

```
Dataset Upload (folder per class)
        │
        ▼
┌─────────────────────────────┐
│  Preprocessing              │  Dataset discovery, image enumeration,
│  (utils/preprocessing.py)   │  reproducible train/test split
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  Feature Extraction           │  Transfer learning backbones:
│  (utils/feature_extraction.py)│  DenseNet121 or ViT-Base/16
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  Classical ML Training        │  Perceptron, Nearest Centroid,
│  (training/)                  │  KNN + RadiusNeighbors ensemble
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  Unified Evaluation           │  Metrics, confusion matrix,
│  (training/evaluation.py)     │  ROC/AUC, classification report
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  Tkinter GUI                  │  Buttons, logs, plots, prediction
│  (app.py)                     │
└─────────────────────────────┘
         │
         ▼
  Comparative Bar Charts & Export
```

---

## 📦 Installation

### **Prerequisites**
- Python 3.10+
- pip
- Git
- NVIDIA GPU (optional but recommended — RTX 3050/3060 or better)
- Windows / Linux / macOS

### **Step 1: Clone the Repository**
```bash
git clone https://github.com/sankshitreddy/plant-disease-vit.git
cd plant-disease-vit
```

### **Step 2: Create a Virtual Environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### **Step 3: Install Dependencies**
```bash
pip install -r requirements.txt
```

> **GPU users (RTX 3050/3060/4060):** The `requirements.txt` pins GPU-enabled TensorFlow and PyTorch. Ensure your NVIDIA driver is up to date.
> ```bash
> nvidia-smi
> ```

### **Step 4: Prepare the Dataset**
1. Download the **PlantVillage** dataset from Kaggle:  
   https://www.kaggle.com/datasets/emmarex/plantdisease
2. Extract it into `datasets/PlantVillage/` so the structure is:
   ```
   datasets/PlantVillage/
   ├── Tomato___Bacterial_spot/
   ├── Tomato___Early_blight/
   ├── Tomato___healthy/
   ├── Potato___Early_blight/
   └── ... (38 class folders)
   ```

### **Step 5: Launch the Application**
```bash
python app.py
```

---

## 🚀 Usage

### **Basic Workflow**

1. **Launch** the app via `python app.py`
2. Click **Upload Dataset** and browse to `datasets/PlantVillage/`
3. Click **DenseNet121 Feature Extraction** — features are extracted and cached to `model/`
4. Click **Train Test Splitting** — 80/20 split with cached shuffled indices
5. Train classical models in any order:
   - **Train Perceptron (DenseNet)**
   - **Train Nearest Centroid**
   - **Train KNN + RadiusNeighbors**
6. Click **Plot Comparative Graphs** to view the bar chart and metrics table

### **Vision Transformer Workflow**

7. Click **ViT Feature Extraction** — downloads `google/vit-base-patch16-224-in21k` (~330 MB) on first run, then extracts CLS-token features
8. Click **Train Perceptron (ViT)** — trains on ViT features with a stratified split
9. Click **Upload Test Image & Predict** — select a single leaf image; the app classifies it and displays the result via OpenCV

### **Button Reference**

| Button | Action |
|--------|--------|
| Upload Dataset | Browse to dataset parent folder (must contain one subfolder per class) |
| DenseNet121 Feature Extraction | Extract ImageNet features and cache to `model/X_densenet.npy` |
| Train Test Splitting | 80/20 split with cached shuffled indices |
| Train Perceptron (DenseNet) | Train/load Perceptron on DenseNet features |
| Train Nearest Centroid | Train/load NearestCentroid classifier |
| Train KNN + RadiusNeighbors | Train/load Voting ensemble |
| ViT Feature Extraction | Extract ViT CLS-token features and cache to `model/X_vit.npz` |
| Train Perceptron (ViT) | Train/load Perceptron on ViT features |
| Upload Test Image & Predict | Single-image inference with OpenCV overlay |
| Plot Comparative Graphs | Bar chart + metrics table of all evaluated models |
| Exit | Close application |

---

## 📁 Project Structure

```
plant-disease-vit/
│
├── app.py                      # Tkinter GUI entry point and experiment orchestration
├── requirements.txt            # Pinned dependencies (TensorFlow GPU, PyTorch CUDA, etc.)
├── README.md                   # This file
│
├── model/                      # Cached features, trained models, shuffled indices
│   ├── X_densenet.npy
│   ├── Y_densenet.npy
│   ├── X_vit.npz
│   ├── Y_vit.npz
│   ├── shuffled_indices.npy
│   ├── Perceptron_model.pkl
│   ├── NearestCentroid_model.pkl
│   ├── KNN_RadiusCombined_model.pkl
│   ├── Perceptron_ViT_model.pkl
│   └── vit_model/              # Cached HuggingFace ViT model & processor
│
├── datasets/                   # Dataset folder (user-provided)
│   └── PlantVillage/
│       ├── Tomato___Bacterial_spot/
│       ├── Tomato___Early_blight/
│       └── ...
│
├── graphs/                     # Auto-generated plots
│   ├── Perceptron_cm.png
│   ├── Perceptron_roc.png
│   ├── comparative_metrics.png
│   └── ...
│
├── outputs/                    # Evaluation outputs (optional export)
│
├── utils/
│   ├── __init__.py
│   ├── helpers.py              # Path management and runtime configuration
│   ├── preprocessing.py        # Dataset loading, image enumeration, train/test split
│   ├── feature_extraction.py # DenseNet121 & ViT feature extraction with caching
│   ├── metrics.py              # Classification metrics & ROC/AUC (binary + multi-class)
│   ├── plotting.py             # Confusion matrices, ROC curves, comparative bar charts
│   └── prediction.py           # Single-image ViT inference + OpenCV visualization
│
└── training/
    ├── __init__.py
    ├── classical_models.py     # Perceptron, Nearest Centroid, KNN+RadiusNeighbors
    ├── vit_models.py           # ViT-based Perceptron training
    └── evaluation.py           # Unified evaluation orchestrator
```

### **Component Overview**

| File / Directory | Role |
|------------------|------|
| `app.py` | Bootstraps Tkinter GUI, manages experiment state, delegates all ML logic to `utils/` and `training/` |
| `utils/preprocessing.py` | Discovers class folders, enumerates images, performs cached reproducible train/test split |
| `utils/feature_extraction.py` | Extracts DenseNet121 or ViT features; caches to `.npy` / `.npz` to avoid redundant computation |
| `utils/metrics.py` | Computes accuracy, precision, recall, F1, sensitivity, specificity, ROC-AUC for binary and multi-class |
| `utils/plotting.py` | Seaborn heatmaps, matplotlib ROC curves, and comparative bar charts across algorithms |
| `utils/prediction.py` | ViT feature extraction for a single image + trained classifier inference + OpenCV display |
| `training/classical_models.py` | Trains Perceptron, NearestCentroid, and KNN+RadiusNeighbors with joblib caching |
| `training/vit_models.py` | Stratified train/test split + Perceptron training on ViT features |
| `training/evaluation.py` | End-to-end evaluation: metrics → text log → confusion matrix → ROC plot |

---

## 🧪 Dataset

### **PlantVillage**
- **Source:** https://github.com/spMohanty/PlantVillage-Dataset or Kaggle
- **Size:** ~54,000 images across 38 classes
- **Classes:** Healthy and diseased leaves for Tomato, Potato, Pepper, etc.
- **Format:** One folder per class, JPEG images
- **Preprocessing:** Resized to 128×128 before feature extraction

### **Custom Datasets**
Any folder structure with one subfolder per class works:
```
your_dataset/
├── class_a/
│   ├── img1.jpg
│   └── img2.jpg
├── class_b/
│   └── ...
```

---

## 🔬 Feature Extraction Pipeline

### **DenseNet121**
- **Base Model:** `tensorflow.keras.applications.DenseNet121`
- **Weights:** ImageNet
- **Pooling:** Global Average Pooling
- **Output Dimension:** 1024-D feature vector per image
- **Preprocessing:** `tensorflow.keras.applications.densenet.preprocess_input`
- **Target Size:** 128×128
- **Cache:** `model/X_densenet.npy`, `model/Y_densenet.npy`

### **Vision Transformer (ViT-Base/16)**
- **Base Model:** `google/vit-base-patch16-224-in21k` (HuggingFace Transformers)
- **Output:** CLS-token from last hidden state
- **Output Dimension:** 768-D feature vector per image
- **Preprocessing:** `ViTImageProcessor`
- **Target Size:** 128×128 (processor handles scaling)
- **Cache:** `model/X_vit.npz`, `model/Y_vit.npz`
- **Model Cache:** `model/vit_model/` (downloaded once, ~330 MB)

---

## 🧠 Model & Training

### **Classifiers**

| Classifier | Library | Key Parameters | Caching |
|------------|---------|----------------|---------|
| **Perceptron** | `sklearn.linear_model.Perceptron` | `max_iter=1, eta0=0.0001` (DenseNet); `max_iter=1000, eta0=0.01` (ViT) | `Perceptron_model.pkl` |
| **Nearest Centroid** | `sklearn.neighbors.NearestCentroid` | Default | `NearestCentroid_model.pkl` |
| **KNN + RadiusNeighbors** | `sklearn.ensemble.VotingClassifier` | `KNeighborsClassifier(n_neighbors=5)` + `RadiusNeighborsClassifier(radius=1.0)` | `KNN_RadiusCombined_model.pkl` |
| **Perceptron (ViT)** | `sklearn.linear_model.Perceptron` | `max_iter=1000, eta0=0.01, stratify=True` | `Perceptron_ViT_model.pkl` |

### **Training Configuration**

| Parameter | Value |
|-----------|-------|
| Train/Test Split | 80% / 20% |
| Random State | 42 |
| Stratify | Yes (ViT workflow) |
| Model Persistence | `joblib.dump(..., compress=5)` |
| Feature Caching | NumPy `.npy` / `.npz` |
| Split Caching | `model/shuffled_indices.npy` |

---

## 📊 Evaluation & Metrics

Every trained model is evaluated with:

- **Accuracy** — overall classification accuracy (%)
- **Precision** — macro-averaged precision (%)
- **Recall** — macro-averaged recall (%)
- **F1-Score** — macro-averaged F1 (%)
- **Sensitivity** — per-class then macro-averaged (%)
- **Specificity** — per-class then macro-averaged (%)
- **ROC-AUC** — binary: standard; multi-class: One-vs-Rest macro average
- **Confusion Matrix** — Seaborn heatmap with class labels
- **Classification Report** — per-class precision/recall/F1 printed to GUI

### **Plot Outputs**

| Plot | Filename Pattern | Library |
|------|------------------|---------|
| Confusion Matrix | `{Algorithm}_cm.png` | Seaborn |
| ROC Curve | `{Algorithm}_roc.png` | Matplotlib |
| Comparative Bar Chart | `comparative_metrics.png` | Matplotlib |

---

## ⚖️ Comparison with End-to-End Deep Learning

| Aspect | End-to-End CNN/ViT | This Project (Transfer Learning + Classical ML) |
|--------|-------------------|---------------------------------------------------|
| Training Time | Hours–Days | Minutes |
| GPU Requirement | High (8 GB+ VRAM) | Moderate (4 GB VRAM sufficient) |
| Interpretability | Low (black box) | Higher (feature vectors + linear/distance models) |
| Data Requirement | 10k+ images per class | Works with 100–500 per class |
| Reproducibility | Complex (many hyperparameters) | Simpler (cached splits + serialized models) |
| Accuracy Potential | State-of-the-art | Strong baseline, competitive on small data |
| Flexibility | Fixed architecture | Easy to swap feature extractors and classifiers |

> **Note:** This project is not meant to beat state-of-the-art fine-tuned CNNs. It is a **research-oriented comparative study** demonstrating that transfer-learned features + classical ML can achieve respectable accuracy with far less compute and complexity.

---

## 🐛 Troubleshooting

### **Common Issues**

#### **1. "CUDA out of memory" during feature extraction**
**Cause:** RTX 3050 (4 GB) or dense dataset exceeds VRAM.  
**Solution:** The code already processes one image at a time, but TensorFlow may grab all VRAM. Add this to the top of `app.py`:
```python
import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
```

#### **2. "ModuleNotFoundError: No module named 'utils'"**
**Cause:** Running `app.py` from outside the project root, or missing `__init__.py`.  
**Solution:**
```bash
cd plant-disease-vit
python app.py
```
Ensure `utils/__init__.py` and `training/__init__.py` exist (can be empty).

#### **3. "No GPU detected" despite having an NVIDIA card**
**Cause:** Wrong TensorFlow/PyTorch wheel installed (CPU-only).  
**Solution:**
```bash
pip uninstall tensorflow torch torchvision -y
pip install -r requirements.txt
```
Verify with `python test_gpu.py` (see below).

#### **4. GUI freezes during feature extraction**
**Cause:** Tkinter is single-threaded; large datasets block the main loop.  
**Solution:** This is expected for 54,000 images. Do not click multiple times. Wait for the text box to print "completed". For faster testing, temporarily reduce the dataset to 3–5 classes.

#### **5. OpenCV window does not appear during prediction**
**Cause:** Headless server or missing display.  
**Solution:** Ensure you are on a machine with a display. On WSL/SSH, prediction will still classify correctly but `cv2.imshow()` may fail.

#### **6. "Model download times out" for ViT**
**Cause:** HuggingFace download of `google/vit-base-patch16-224-in21k` is slow.  
**Solution:** The model is cached to `model/vit_model/` after first download. Ensure a stable internet connection for the initial run.

### **Quick Verification Scripts**

**Check GPU access:**
```python
# test_gpu.py
import tensorflow as tf
import torch
print("TensorFlow GPUs:", tf.config.list_physical_devices('GPU'))
print("PyTorch CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

**Check dataset structure:**
```python
import os
from utils.preprocessing import load_categories
path = "datasets/PlantVillage"
print(load_categories(path))
```

---

## 🤝 Contributing

Contributions are welcome! This is an undergraduate research project, so improvements to modularity, documentation, or additional classical classifiers are appreciated.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AddSVMClassifier`)
3. Commit your changes (`git commit -m 'feat: Add SVM classifier comparison'`)
4. Push to the branch (`git push origin feature/AddSVMClassifier`)
5. Open a Pull Request

**Commit Message Format:**
- `feat:` New feature or classifier
- `fix:` Bug fix
- `docs:` Documentation update
- `refactor:` Code restructuring
- `chore:` Maintenance

---

## 🗺️ Roadmap

- [ ] Add SVM and Random Forest classifiers for broader comparison
- [ ] Add data augmentation pipeline (rotation, flip, brightness) for robustness testing
- [ ] Support for custom dataset upload via GUI drag-and-drop
- [ ] Export evaluation reports to PDF/CSV
- [ ] Batch prediction on entire test folders
- [ ] Grad-CAM / attention visualization for interpretability
- [ ] Fine-tune the ViT backbone (unfreeze last layers) instead of frozen features
- [ ] Cross-validation support for more rigorous evaluation

---

## 📝 Changelog

### **v1.0 (2024–2025)**
- ✨ Modular refactor from monolithic `Main.py` to `app.py` + `utils/` + `training/`
- ✨ DenseNet121 transfer learning feature extraction with caching
- ✨ Vision Transformer (ViT-Base/16) feature extraction with HuggingFace Transformers
- ✨ Classical ML classifiers: Perceptron, Nearest Centroid, KNN + RadiusNeighbors
- ✨ Unified evaluation: accuracy, precision, recall, F1, sensitivity, specificity, ROC-AUC
- ✨ Binary and multi-class ROC curve support
- ✨ Tkinter GUI with real-time logging and matplotlib integration
- ✨ Single-image prediction pipeline with OpenCV overlay
- ✨ Comparative bar chart plotting across all trained models
- ✨ Reproducible train/test splits with cached shuffled indices
- ✨ Model and feature caching via joblib and NumPy
- 🐛 Fixed duplicated ROC/AUC and plotting logic from original monolithic file
- 🐛 Fixed per-class sensitivity/specificity computation for multi-class datasets

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**M. Sankshit Reddy**

---

## 🙏 Acknowledgments

- [TensorFlow](https://tensorflow.org/) — DenseNet121 backbone and Keras preprocessing
- [PyTorch](https://pytorch.org/) — ViT inference backend
- [HuggingFace Transformers](https://huggingface.co/) — `google/vit-base-patch16-224-in21k` model and processor
- [scikit-learn](https://scikit-learn.org/) — Classical ML classifiers and metrics
- [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) — Open-source plant disease image dataset
- [Seaborn](https://seaborn.pydata.org/) & [Matplotlib](https://matplotlib.org/) — Visualization

---

## 📞 Support

For issues, questions, or suggestions:

- 🐛 **GitHub Issues**: [Create an Issue](https://github.com/sankshitreddy/plant-disease-vit/issues)
- 📧 **Email**: m.sankshitreddy@gmail.com

---

<div align="center">

**Made with 🌱 for the AI/ML + Agriculture research community**

⭐ Star this repo if it helped your plant disease diagnosis research!

**🤖 Transfer Learning × Vision Transformers × Classical ML. Research-oriented. Reproducible. 🌿**

</div>
