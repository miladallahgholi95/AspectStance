"""AspectStance for new posts (Section 4.6)."""

import numpy as np

from classifier import StanceClassifier
from clustering import nearest_center, select_clusters
from representation import fit_projection


class AspectStance:
    """Fit on the embeddings of one target. Leave out the glosses to get AspectStance-Lite."""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, posts, stances, glosses=None):
        self.projection = fit_projection(posts, self.seed)
        vectors = self._represent(self.projection.embedding_, glosses)
        self.clusters = select_clusters(vectors, self.seed)
        self.classifier = StanceClassifier(self.seed, self.clusters.centers).fit(vectors, stances)
        return self

    def predict(self, posts, glosses=None):
        """Return the stance and the cluster number, starting at 1, of every post."""
        vectors = self._represent(self.projection.transform(posts), glosses)
        return self.classifier.predict(vectors), nearest_center(vectors, self.clusters.centers) + 1

    def _represent(self, projected_posts, glosses):
        if glosses is None:
            return projected_posts
        return np.hstack([projected_posts, self.projection.transform(glosses)])
