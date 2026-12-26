"""Fill the prompt templates of Figure 2, Appendix A, and the supplement."""

from pathlib import Path

TEMPLATES = Path(__file__).parent / "templates"

LABEL_DEFINITIONS = {
    "FAVOR": (
        "The tweet explicitly or implicitly supports, defends, praises, or advocates for the Target "
        "(including criticizing the Target's opponents to bolster the Target)."
    ),
    "AGAINST": (
        "The tweet explicitly or implicitly opposes, criticizes, mocks, or rejects the Target "
        "(including supporting the Target's opponents to undermine the Target)."
    ),
    "NONE": (
        "The tweet is neutral, purely informational/news-reporting, ambiguous, or does not express "
        "a clear stance toward the Target."
    ),
}


def gloss(target, post):
    return _fill("gloss", target=target.name, tweet=post)


def zero_shot(target, post):
    return _fill("zero_shot", target=target.name, tweet=post, **_label_fields(target))


def few_shot(target, post, examples):
    """`examples` holds the Post and Stance of the retrieved training posts."""
    blocks = [
        f'Target: "{target.name}"\nTweet: "{example.Post}"\nStance: {example.Stance}'
        for example in examples.itertuples()
    ]
    return _fill(
        "few_shot",
        target=target.name,
        tweet=post,
        examples="\n\n".join(blocks),
        **_label_fields(target),
    )


def cluster_name(target, members):
    blocks = [f"Tweet: {member.Post}\nGloss: {member.Gloss}" for member in members.itertuples()]
    return _fill("cluster_name", target=target.name, tweets_and_glosses="\n\n".join(blocks))


def cluster_themes(target, posts):
    rows = [f"{_one_line(row.Post)} | {row.Aspect} | {_one_line(row.Gloss)}" for row in posts.itertuples()]
    return _fill("cluster_themes", target=target.name, rows="\n".join(rows))


def _label_fields(target):
    *others, last = target.labels
    separator = ", or " if len(others) > 1 else " or "
    return {
        "label_definitions": "\n".join(f"- {label}: {LABEL_DEFINITIONS[label]}" for label in target.labels),
        "label_choices": ", ".join(others) + separator + last,
    }


def _fill(template, **fields):
    return (TEMPLATES / f"{template}.txt").read_text(encoding="utf-8").format(**fields)


def _one_line(text):
    return " ".join(text.split())
