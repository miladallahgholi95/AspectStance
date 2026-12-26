"""Stance classifiers: the soft-voting ensemble (Section 4.5) and the linear baseline (Section 5.3)."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

import config
from clustering import nearest_center
from evaluation import f1_avg


class StanceClassifier:
    """KNN, XGBoost, and a random forest with equal votes.

    Without centers, the input is the text vector v. With centers, it is [v; onehot(c)].
    """

    def __init__(self, seed, centers=None):
        knn = KNeighborsClassifier(**config.KNN)
        xgboost = XGBClassifier(**config.XGBOOST, random_state=seed)
        forest = RandomForestClassifier(**config.RANDOM_FOREST, random_state=seed, n_jobs=-1)
        self.centers = centers
        self.ensemble = VotingClassifier(
            [("KNN", knn), ("XGBoost", xgboost), ("Random forest", forest)], voting="soft"
        )

    def fit(self, vectors, stances):
        self.ensemble.fit(self.inputs(vectors), stances)
        return self

    def inputs(self, vectors):
        """Add the one-hot cluster feature to the unnormalized text vectors (Eq. 8)."""
        if self.centers is None:
            return vectors
        one_hot = np.eye(len(self.centers))[nearest_center(vectors, self.centers)]
        return np.hstack([vectors, one_hot])

    def predict(self, vectors):
        """Return the label with the highest mean probability (Eq. 9)."""
        return self.ensemble.predict(self.inputs(vectors))

    def probabilities(self, vectors):
        return pd.DataFrame(self.ensemble.predict_proba(self.inputs(vectors)), columns=self.ensemble.classes_)

    def predict_by_learner(self, vectors):
        """Return the predictions of the three learners before voting."""
        inputs = self.inputs(vectors)
        return {
            name: self.ensemble.classes_[learner.predict(inputs)]
            for name, learner in self.ensemble.named_estimators_.items()
        }


def tuned_logistic_regression():
    """Logistic regression with C selected by stratified cross-validation on the training split."""
    return GridSearchCV(
        LogisticRegression(),
        {"C": config.REGULARIZATION_GRID},
        scoring=make_scorer(f1_avg),
        cv=StratifiedKFold(config.CROSS_VALIDATION_FOLDS),
        n_jobs=-1,
    )
