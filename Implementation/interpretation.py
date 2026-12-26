"""Cluster names and common themes. Neither is used for prediction (Section 4.4, Appendix E)."""

import config
import prompts
from dataset import load_clusters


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


def _save(target, name, text):
    path = config.RESULTS_DIR / target.benchmark / target.key / f"{name}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(path)
