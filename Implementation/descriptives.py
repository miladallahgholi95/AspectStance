"""Descriptive statistics of the training glosses and clusters (Sections 4.1, 6.3, and 6.5, Appendix E)."""

import pandas as pd

from dataset import TARGETS, load_clusters
from interpretation import THEME_CATEGORIES, read_theme_counts
from report import save_tables

FORMULAIC_OPENING = r"(?i)^(?:this post|this tweet|the author|the writer|the post|the tweet)\b"
EVALUATIVE_WORD = r"(?i)\b(?:supports|opposes|endorses|condemns|criticises|criticizes|praises|mocks)\b"
INDIRECT_WORD = r"(?i)\bindirect\b"

# Released clusters with "indirect" in their names (Table 7)
INDIRECT_CLUSTERS = [
    ("Atheism", 4),
    ("Climate_Change", 6),
    ("Feminist_Movement", 6),
    ("Hillary_Clinton", 4),
    ("Hillary_Clinton", 5),
    ("Legalization_of_Abortion", 4),
]


def write_descriptives():
    posts = pd.concat(
        [load_clusters(target).assign(Benchmark=target.benchmark, Target=target.key) for target in TARGETS],
        ignore_index=True,
    )
    tables = {"gloss_statistics": gloss_statistics(posts), "indirect_clusters": indirect_clusters(posts)}

    themes = [read_theme_counts(target) for target in TARGETS]
    if any(len(counts) for counts in themes):
        tables["theme_counts"] = check_sizes(pd.concat(themes, ignore_index=True), posts)
        tables["theme_coverage"] = theme_coverage(tables["theme_counts"])
    save_tables(tables)


def gloss_statistics(posts):
    """Length, formulaic openings, and evaluative wording, for each target and for all glosses."""
    groups = [*posts.groupby("Target", sort=False), ("All", posts)]
    return pd.DataFrame([{"Target": name, **_describe_glosses(group)} for name, group in groups])


def _describe_glosses(posts):
    words = posts["Gloss"].str.split().str.len()
    in_gloss = posts["Gloss"].str.contains(EVALUATIVE_WORD, na=False)
    in_post = posts["Post"].str.contains(EVALUATIVE_WORD, na=False)
    return {
        "Glosses": len(posts),
        "Min words": words.min(),
        "Q1": words.quantile(0.25),
        "Median": words.median(),
        "Q3": words.quantile(0.75),
        "Max words": words.max(),
        "Formulaic openings": posts["Gloss"].str.contains(FORMULAIC_OPENING, na=False).sum(),
        "Evaluative glosses": in_gloss.sum(),
        "Evaluative posts": in_post.sum(),
        "Evaluative gloss only": (in_gloss & ~in_post).sum(),
    }


def indirect_clusters(posts):
    """Compare the SemEval clusters of indirect mentions with the other SemEval clusters."""
    semeval = posts[posts["Benchmark"] == "SemEval"]
    clusters = pd.MultiIndex.from_frame(semeval[["Target", "Aspect"]])
    is_indirect = clusters.isin(INDIRECT_CLUSTERS)
    rows = []
    for name, members in (("Indirect", semeval[is_indirect]), ("Other", semeval[~is_indirect])):
        without_stance = (members["Stance"] == "NONE").sum()
        rows.append(
            {
                "Clusters": name,
                "Posts": len(members),
                "None": without_stance,
                "None %": 100 * without_stance / len(members),
                "Glosses with indirect": members["Gloss"].str.contains(INDIRECT_WORD).sum(),
            }
        )
    return pd.DataFrame(rows)


def check_sizes(counts, posts):
    """Every post of an assessed target must be in exactly one category."""
    sizes = posts[posts["Target"].isin(counts["Target"])].groupby(["Target", "Aspect"]).size()
    counted = counts.set_index(["Target", "Aspect"])["Posts"].reindex(sizes.index, fill_value=0)
    if not counted.equals(sizes):
        wrong = list(sizes.index[counted != sizes])
        raise ValueError(f"The theme counts do not match the size of these clusters: {wrong}")
    return counts


def theme_coverage(counts):
    """Share of posts that match the theme of their cluster (Figure 6)."""
    groups = [*counts.groupby("Target", sort=False), *counts.groupby("Benchmark", sort=False)]
    return pd.DataFrame([{"Group": name, **_coverage(clusters)} for name, clusters in groups])


def _coverage(clusters):
    direct = clusters["Direct"]
    combined = direct + clusters["Gloss needed"]
    size = clusters[THEME_CATEGORIES].sum(axis=1)
    return {
        "Clusters": len(clusters),
        "D %": 100 * (direct / size).mean(),
        "D+G %": 100 * (combined / size).mean(),
        "D % of posts": 100 * direct.sum() / size.sum(),
        "D+G % of posts": 100 * combined.sum() / size.sum(),
        "Majority D": (direct > size / 2).sum(),
        "Majority D+G": (combined > size / 2).sum(),
    }
