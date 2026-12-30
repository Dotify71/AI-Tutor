"""Batch embedding layer reusing the configured embedding model."""

from __future__ import annotations

import numpy as np
from .. import llm


def embed_texts(texts: list[str], batch_size: int = 32, is_query: bool = False) -> np.ndarray:
    """Generate L2-normalized embeddings in batches."""
    if not texts:
        return np.zeros((0, llm.DIM), dtype="float32")
    prefix = "search_query: " if is_query else "search_document: "
    prefixed = [f"{prefix}{t}" for t in texts]
    batches = [
        llm.embed(prefixed[i : i + batch_size])
        for i in range(0, len(prefixed), batch_size)
    ]
    return np.vstack(batches) if len(batches) > 1 else batches[0]
