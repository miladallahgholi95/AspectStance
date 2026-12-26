"""Zero-shot and few-shot prompting baselines (Section 5.3, Appendices A.2 and A.3)."""

import numpy as np

import config
import prompts
from dataset import load_posts
from embeddings import embed_column
from experiment import is_finished, prediction_table, results_folder, save
from representation import unit_length

ZERO_SHOT = "Zero-shot"
FEW_SHOT = "Few-shot"


def run_zero_shot(target, llm):
    test = load_posts(target, "Test")
    requests = [prompts.zero_shot(target, post) for post in test["Post"]]
    _predict(target, test, requests, ZERO_SHOT, llm)


def run_few_shot(target, llm):
    train, test = load_posts(target, "Train"), load_posts(target, "Test")
    train_vectors = embed_column(target, "Train", train, "Post")
    test_vectors = embed_column(target, "Test", test, "Post")
    neighbors = retrieve_examples(train_vectors, train["Stance"], test_vectors, target.labels)
    requests = [
        prompts.few_shot(target, post, train.iloc[rows]) for post, rows in zip(test["Post"], neighbors)
    ]
    _predict(target, test, requests, FEW_SHOT, llm)


def retrieve_examples(train_vectors, stances, test_vectors, labels):
    """Return the rows of the most similar training posts of every label, one list per test post."""
    similarity = unit_length(test_vectors) @ unit_length(train_vectors).T
    nearest = []
    for label in labels:
        rows = np.flatnonzero(stances == label)
        order = np.argsort(-similarity[:, rows], axis=1, kind="stable")
        nearest.append(rows[order[:, : config.EXAMPLES_PER_LABEL]])
    return np.hstack(nearest)


def stance_reader(labels):
    def read(answer):
        stance = answer.strip().upper()
        if stance not in labels:
            raise ValueError(f"Expected one of {labels}")
        return stance

    return read


def _predict(target, test, requests, system, llm):
    folder = results_folder(target, system.lower().replace("-", "_"))
    if not is_finished(folder):
        read_stance = stance_reader(target.labels)
        answers = llm.ask_all(requests, read_stance, description=f"{target.key} {system}")
        save(folder, predictions=prediction_table(test, system, answers))
