"""Projection of the embeddings with UMAP (Section 4.2, Eqs. 5 and 6)."""

import numpy as np
from sklearn.preprocessing import normalize
from umap import UMAP

import config


def fit_projection(train_posts, seed):
    """Fit the mapping U on the training posts. Every other text is projected with it."""
    return UMAP(**config.UMAP, random_state=seed, n_jobs=1).fit(train_posts)


def unit_length(vectors):
    return normalize(np.asarray(vectors, dtype=np.float64))
