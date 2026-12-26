"""Embedding extraction with Voyage AI (Section 4.2). Every set of vectors is stored after one pass."""

import hashlib
import json

import numpy as np
import voyageai
from tqdm import tqdm

import config
from dataset import load_split

BATCH_SIZE = 128


def embed_target(target):
    """Extract the vectors of the training and test posts and of their glosses."""
    for split in ("Train", "Test"):
        table = load_split(target, split)
        for column in ("Post", "Gloss"):
            vectors = embed_column(target, split, table, column)
            print(f"{target.key} {split} {column}: {len(vectors)} vectors, {vectors.shape[1]} dimensions")


def embed_column(target, split, table, column):
    return embed(table[column], f"{target.benchmark}/{target.key}/{split}_{column}")


def embed(texts, name):
    """Return one vector per text. The file name contains a hash, so changed texts are embedded again."""
    texts = list(texts)
    path = config.CACHE_DIR / "embeddings" / f"{name}_{_fingerprint(texts)}.npy"
    if not path.exists():
        vectors = _request(texts, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
    return np.load(path)


def _request(texts, name):
    client = voyageai.Client(max_retries=8)
    vectors = []
    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc=f"Embeddings {name}"):
        response = client.embed(
            texts[start : start + BATCH_SIZE],
            model=config.EMBEDDING_MODEL,
            output_dimension=config.EMBEDDING_DIMENSIONS,
        )
        vectors.extend(response.embeddings)
    return np.array(vectors, dtype=np.float32)


def _fingerprint(texts):
    request = json.dumps([config.EMBEDDING_MODEL, config.EMBEDDING_DIMENSIONS, texts])
    return hashlib.sha256(request.encode()).hexdigest()[:12]
