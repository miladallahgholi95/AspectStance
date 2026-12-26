"""Models and folders come from .env. The settings of the experiments are fixed below."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT = Path(__file__).resolve().parent
load_dotenv(PROJECT / ".env")


def _setting(name, default):
    return os.getenv(name) or default


LLM_MODEL = _setting("LLM_MODEL", "gpt-6-luna")
THEME_MODEL = _setting("THEME_MODEL", "gpt-6.3-astra")
EMBEDDING_MODEL = _setting("EMBEDDING_MODEL", "voyage-4-large")
MAX_WORKERS = int(_setting("MAX_WORKERS", "8"))

DATA_DIR = PROJECT / _setting("DATA_DIR", "data")
GLOSS_DIR = PROJECT / _setting("GLOSS_DIR", "../Glosses")
ASPECT_DIR = PROJECT / _setting("ASPECT_DIR", "../Aspects")
CACHE_DIR = PROJECT / _setting("CACHE_DIR", "cache")
RESULTS_DIR = PROJECT / _setting("RESULTS_DIR", "results")

SEMEVAL_FILES = {
    "Train": _setting("SEMEVAL_TRAIN_FILE", "trainingdata-all-annotations.txt"),
    "Test": _setting("SEMEVAL_TEST_FILE", "testdata-taskA-all-annotations.txt"),
}

# Section 5.4 and Table 14
SEEDS = range(10)
GENERATION = {"temperature": 0.1, "reasoning": {"effort": "high"}}
THEME_GENERATION = {"reasoning": {"effort": "max"}}
EMBEDDING_DIMENSIONS = 1024
UMAP = {
    "n_components": 20,
    "n_neighbors": 15,
    "min_dist": 0.1,
    "learning_rate": 1.0,
    "metric": "cosine",
    "compatibility_layout": True,
}
CLUSTER_COUNTS = range(2, 31)
KNN = {"n_neighbors": 5}
XGBOOST = {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.3, "min_child_weight": 1}
RANDOM_FOREST = {"n_estimators": 100}

# Section 5.3
RANDOM_CENTER_DRAWS = 5
REGULARIZATION_GRID = [10.0**j for j in range(-3, 4)]
CROSS_VALIDATION_FOLDS = 10
EXAMPLES_PER_LABEL = 5
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 42
