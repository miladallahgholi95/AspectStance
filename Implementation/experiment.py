"""The ensembles, the random centers, and the linear baseline (Sections 5.3 and 5.4)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from classifier import StanceClassifier, tuned_logistic_regression
from clustering import nearest_center, random_centers, select_clusters
from dataset import load_split
from embeddings import embed_column
from representation import fit_projection

FULL = "Full"
LITE = "Lite"
ENRICHED = "Enriched baseline"
POST = "Post baseline"
RANDOM = "Random centers"
LOGISTIC = "Logistic regression"


@dataclass
class Views:
    """The same kind of vector for the training and test posts."""

    train: np.ndarray
    test: np.ndarray

    def join(self, other):
        return Views(np.hstack([self.train, other.train]), np.hstack([self.test, other.test]))


def run_target(target, seeds):
    """Evaluate every fitted system on one target. Finished seeds are skipped."""
    train, test = load_split(target, "Train"), load_split(target, "Test")
    posts = embed_views(target, train, test, "Post")
    glosses = embed_views(target, train, test, "Gloss")

    folder = results_folder(target, "logistic_regression")
    if not is_finished(folder):
        save(folder, predictions=linear_baseline(train, test, posts.join(glosses)))

    for seed in seeds:
        folder = results_folder(target, f"seed_{seed}")
        if not is_finished(folder):
            print(f"{target.key}, seed {seed}", flush=True)
            save(folder, **refit(train, test, posts, glosses, seed))


def embed_views(target, train, test, column):
    return Views(embed_column(target, "Train", train, column), embed_column(target, "Test", test, column))


def linear_baseline(train, test, embeddings):
    model = tuned_logistic_regression().fit(embeddings.train, train["Stance"])
    return prediction_table(test, LOGISTIC, model.predict(embeddings.test))


def refit(train, test, posts, glosses, seed):
    """Fit the projection, the clusters, and all ensembles once."""
    projection = fit_projection(posts.train, seed)
    post = Views(projection.embedding_, projection.transform(posts.test))
    gloss = Views(projection.transform(glosses.train), projection.transform(glosses.test))
    text = post.join(gloss)

    lite = select_clusters(post.train, seed)
    full = select_clusters(text.train, seed)
    systems = {
        POST: (post, None),
        LITE: (post, lite.centers),
        ENRICHED: (text, None),
        FULL: (text, full.centers),
    }

    tables = []
    for name, (vectors, centers) in systems.items():
        classifier = StanceClassifier(seed, centers).fit(vectors.train, train["Stance"])
        tables.append(prediction_table(test, name, classifier.predict(vectors.test), seed))
        if name in (ENRICHED, FULL):
            for learner, stances in classifier.predict_by_learner(vectors.test).items():
                tables.append(prediction_table(test, f"{learner} {name}", stances, seed))
        if name == FULL:
            probabilities = pd.concat(
                [test[["ID", "Stance"]], classifier.probabilities(vectors.test)], axis=1
            )

    for draw in range(config.RANDOM_CENTER_DRAWS):
        centers = random_centers(text.train, len(full.centers), seed, draw)
        classifier = StanceClassifier(seed, centers).fit(text.train, train["Stance"])
        tables.append(prediction_table(test, RANDOM, classifier.predict(text.test), seed, draw))

    return {
        "predictions": pd.concat(tables),
        "probabilities": probabilities,
        "silhouettes": silhouette_table({FULL: full, LITE: lite}, seed),
        "clusters": pd.DataFrame({"ID": train["ID"], "Aspect": nearest_center(text.train, full.centers) + 1}),
    }


def prediction_table(test, system, predictions, seed=0, draw=0):
    return pd.DataFrame(
        {
            "System": system,
            "Seed": seed,
            "Draw": draw,
            "ID": test["ID"],
            "Stance": test["Stance"],
            "Prediction": predictions,
        }
    )


def silhouette_table(clusters_by_system, seed):
    return pd.DataFrame(
        [
            {"System": system, "Seed": seed, "K": k, "Silhouette": silhouette}
            for system, clusters in clusters_by_system.items()
            for k, silhouette in clusters.silhouettes.items()
        ]
    )


def results_folder(target, run):
    return config.RESULTS_DIR / target.benchmark / target.key / run


def is_finished(folder):
    return (folder / "predictions.csv").exists()


def save(folder, predictions, **tables):
    """Write the predictions last, because they mark the run as finished."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in {**tables, "predictions": predictions}.items():
        table.to_csv(folder / f"{name}.csv", index=False)
