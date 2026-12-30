"""Vector store using FAISS (with numpy fallback) and incremental doc_id updates."""

from __future__ import annotations

from dataclasses import asdict
import numpy as np

from ..processing.documents import ProcessedChunk

try:
    import faiss  # type: ignore
except Exception:
    faiss = None


class DriveVectorStore:
    def __init__(self) -> None:
        self.chunks: list[dict] = []
        self.vectors: np.ndarray | None = None
        self.doc_versions: dict[str, str] = {}
        self._index = None

    def upsert_document(
        self,
        doc_id: str,
        modified_time: str,
        chunks: list[ProcessedChunk],
        embeddings: np.ndarray,
    ) -> bool:
        """Insert or update a document's chunks. Returns False if unchanged."""
        if self.doc_versions.get(doc_id) == modified_time:
            return False

        # Remove old chunks for this doc_id if re-syncing
        if doc_id in self.doc_versions:
            keep = [i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id]
            self.chunks = [self.chunks[i] for i in keep]
            if self.vectors is not None and len(keep) > 0:
                self.vectors = self.vectors[keep]
            else:
                self.vectors = None

        if chunks:
            new_meta = [asdict(c) for c in chunks]
            self.chunks.extend(new_meta)
            self.vectors = (
                embeddings
                if self.vectors is None
                else np.vstack([self.vectors, embeddings])
            )
        self.doc_versions[doc_id] = modified_time
        self._rebuild_index()
        return True

    def _rebuild_index(self) -> None:
        if faiss is None or self.vectors is None or len(self.vectors) == 0:
            self._index = None
            return
        dim = self.vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(self.vectors.astype("float32"))
        self._index = index

    def search(self, query_vec: np.ndarray, top_k: int = 4) -> list[tuple[dict, float]]:
        if self.vectors is None or len(self.chunks) == 0:
            return []
        q = query_vec.reshape(1, -1).astype("float32")
        k = min(top_k, len(self.chunks))
        if self._index is not None:
            scores, indices = self._index.search(q, k)
            return [
                (self.chunks[int(idx)], float(score))
                for score, idx in zip(scores[0], indices[0])
                if idx >= 0
            ]
        sims = (self.vectors @ q.T).ravel()
        top_idx = np.argsort(-sims)[:k]
        return [(self.chunks[int(i)], float(sims[i])) for i in top_idx]


VECTOR_STORE = DriveVectorStore()
