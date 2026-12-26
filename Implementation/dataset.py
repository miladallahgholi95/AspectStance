"""Targets, posts, glosses, and clusters (Section 5.1)."""

import csv
from dataclasses import dataclass

import pandas as pd

import config

LAST_TRIAL_ID = 100


@dataclass(frozen=True)
class Target:
    benchmark: str
    key: str
    name: str
    pstance_file: str = ""

    @property
    def labels(self):
        if self.benchmark == "PStance":
            return ["FAVOR", "AGAINST"]
        return ["FAVOR", "AGAINST", "NONE"]


TARGETS = [
    Target("PStance", "Joe_Biden", "Joe Biden", "biden"),
    Target("PStance", "Bernie_Sanders", "Bernie Sanders", "bernie"),
    Target("PStance", "Donald_Trump", "Donald Trump", "trump"),
    Target("SemEval", "Atheism", "Atheism"),
    Target("SemEval", "Climate_Change", "Climate Change is a Real Concern"),
    Target("SemEval", "Feminist_Movement", "Feminist Movement"),
    Target("SemEval", "Hillary_Clinton", "Hillary Clinton"),
    Target("SemEval", "Legalization_of_Abortion", "Legalization of Abortion"),
]


def load_posts(target, split):
    """Return the ID, Post, and Stance of every post in the "Train" or "Test" split."""
    if target.benchmark == "PStance":
        path = config.DATA_DIR / "PStance" / f"raw_{split.lower()}_{target.pstance_file}.csv"
        posts = _read_table(path)
        posts["ID"] = range(len(posts))
    else:
        posts = _read_table(config.DATA_DIR / "SemEval" / config.SEMEVAL_FILES[split])
        posts = posts[(posts["Target"] == target.name) & (posts["ID"] > LAST_TRIAL_ID)]

    posts = posts.rename(columns={"Tweet": "Post"}).reset_index(drop=True)
    posts["Stance"] = posts["Stance"].str.strip().str.upper()
    return posts[["ID", "Post", "Stance"]]


def load_split(target, split):
    """Return the posts of a split together with their glosses."""
    posts = load_posts(target, split)
    return _join(posts, pd.read_excel(gloss_path(target, split)), f"{target.key} {split} glosses")


def load_clusters(target):
    """Return the training posts and glosses with their cluster in the stored Full partition."""
    matches = sorted((config.ASPECT_DIR / target.benchmark).glob(f"{target.key}_Aspects.*"))
    if not matches:
        raise FileNotFoundError(
            f"No cluster file found for {target.key} in {config.ASPECT_DIR / target.benchmark}"
        )
    return _join(load_split(target, "Train"), _read_table(matches[0]), f"{target.key} clusters")


def gloss_path(target, split):
    suffix = "Glosses" if split == "Train" else "Test_Glosses"
    return config.GLOSS_DIR / split / target.benchmark / f"{target.key}_{suffix}.xlsx"


def _join(posts, annotations, description):
    joined = posts.merge(annotations, on="ID", validate="one_to_one")
    if not len(joined) == len(posts) == len(annotations):
        raise ValueError(
            f"{description}: {len(posts)} posts and {len(annotations)} annotations "
            f"share only {len(joined)} IDs. Check that the source file is the original one."
        )
    return joined


def _read_table(path):
    if path.suffix == ".xlsx":
        return pd.read_excel(path)
    if path.suffix == ".txt":
        return pd.read_csv(path, sep="\t", encoding="cp1252", quoting=csv.QUOTE_NONE)
    return pd.read_csv(path)
