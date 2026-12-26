"""Target-specific clusters and the assignment of posts to them (Sections 4.3 and 4.6)."""

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin, silhouette_score

import config
from representation import unit_length


@dataclass(frozen=True)
class Clusters:
    centers: np.ndarray
    silhouettes: dict


def select_clusters(train_vectors, seed):
    """Run K-means for every K and keep the partition with the highest cosine silhouette (Eq. 7)."""
    points = unit_length(train_vectors)
    partitions, silhouettes = {}, {}
    for k in config.CLUSTER_COUNTS:
        partitions[k] = KMeans(n_clusters=k, random_state=seed).fit(points)
        silhouettes[k] = silhouette_score(points, partitions[k].labels_, metric="cosine")

    best_k = max(silhouettes, key=lambda k: (silhouettes[k], k))
    return Clusters(_largest_first(partitions[best_k]), silhouettes)


def nearest_center(vectors, centers):
    """Return the index of the nearest center for every post (Eq. 10)."""
    return pairwise_distances_argmin(unit_length(vectors), centers)


def random_centers(train_vectors, count, seed, draw):
    """Pick random training posts as centers (the control of Section 5.3)."""
    rng = np.random.default_rng([seed, draw])
    chosen = rng.choice(len(train_vectors), size=count, replace=False)
    return unit_length(train_vectors)[chosen]


def _largest_first(partition):
    sizes = np.bincount(partition.labels_)
    return partition.cluster_centers_[np.argsort(-sizes, kind="stable")]
