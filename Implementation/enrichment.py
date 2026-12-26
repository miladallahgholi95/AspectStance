"""Text enrichment: one gloss for every pair of post and target (Section 4.1, Eq. 4)."""

import json

import pandas as pd

import prompts
from dataset import gloss_path, load_posts


def write_glosses(target, posts, llm):
    requests = [prompts.gloss(target, post) for post in posts]
    return llm.ask_all(requests, parse=read_gloss, description=f"{target.key} glosses")


def read_gloss(answer):
    """Extract the gloss from the JSON answer of the model."""
    content = json.loads(answer)
    gloss = content.get("gloss") if isinstance(content, dict) else None
    if not isinstance(gloss, str) or not gloss.strip():
        raise ValueError("The answer has no gloss")
    return gloss.strip()


def save_glosses(target, llm):
    """Create the gloss files of a target. Existing files are kept."""
    for split in ("Train", "Test"):
        path = gloss_path(target, split)
        if path.exists():
            print(f"{path} already exists")
            continue
        posts = load_posts(target, split)
        glosses = pd.DataFrame({"ID": posts["ID"], "Gloss": write_glosses(target, posts["Post"], llm)})
        path.parent.mkdir(parents=True, exist_ok=True)
        glosses.to_excel(path, index=False)
