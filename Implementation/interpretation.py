"""Cluster names and common themes. Neither is used for prediction (Section 4.4, Appendix E)."""

import re

import pandas as pd

import config
import prompts
from dataset import load_clusters

THEME_CATEGORIES = ["Direct", "Gloss needed", "Unclear", "Other"]
THEME_COUNTS = re.compile(
    r"Cluster ID:\W*(\d+).*?D\s*=\s*(\d+)\W+G\s*=\s*(\d+)\W+U\s*=\s*(\d+)\W+O\s*=\s*(\d+)", re.DOTALL
)


def name_clusters(target, llm):
    """Save a name and summary for every cluster of the stored Full partition."""
    clusters = list(load_clusters(target).groupby("Aspect"))
    requests = [prompts.cluster_name(target, members) for _, members in clusters]
    answers = llm.ask_all(requests, description=f"{target.key} names")
    sections = [
        f"Cluster {number} ({len(members)} posts)\n{answer}"
        for (number, members), answer in zip(clusters, answers)
    ]
    _save(target, "cluster_names", "\n\n".join(sections))


def assess_themes(target, llm):
    """Save the coverage of the most common theme in every cluster."""
    _save(target, "cluster_themes", llm.ask(prompts.cluster_themes(target, load_clusters(target))))


def read_theme_counts(target):
    """Return the number of posts in each category for every assessed cluster."""
    path = _path(target, "cluster_themes")
    clusters = THEME_COUNTS.findall(path.read_text(encoding="utf-8")) if path.exists() else []
    counts = pd.DataFrame(clusters, columns=["Aspect", *THEME_CATEGORIES]).astype(int)
    counts["Posts"] = counts[THEME_CATEGORIES].sum(axis=1)
    counts.insert(0, "Target", target.key)
    counts.insert(0, "Benchmark", target.benchmark)
    return counts


def _path(target, name):
    return config.RESULTS_DIR / target.benchmark / target.key / f"{name}.txt"


def _save(target, name, text):
    path = _path(target, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(path)
