"""
Lightweight helpers for path management and runtime configuration.
"""

import os

DEFAULT_MODEL_DIR = "model"
DEFAULT_OUTPUT_DIR = "outputs"
DEFAULT_GRAPH_DIR = "graphs"
DEFAULT_DATASET_DIR = "datasets"


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)