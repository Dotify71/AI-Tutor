"""FastAPI routes for Google Drive sync and RAG Q&A."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import llm
from ..connectors.gdrive import fetch_drive_files
from ..embedding.embedder import embed_texts
from ..processing.documents import process_drive_file
from ..search.vector_store import VECTOR_STORE

router = APIRouter()


class SyncRequest(BaseModel):
    folder_id: str | None = None
    local_dir: str | None = None


class AskRequest(BaseModel):
    query: str
    top_k: int = 4


@router.post("/sync-drive")
def sync_drive(req: SyncRequest | None = None):
    req = req or SyncRequest()
    try:
        files = fetch_drive_files(folder_id=req.folder_id, local_dir=req.local_dir)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    synced = 0
    skipped_unchanged = 0
    warnings: list[dict] = []

    for f in files:
        if VECTOR_STORE.doc_versions.get(f.doc_id) == f.modified_time:
            skipped_unchanged += 1
            continue
        chunks, warning = process_drive_file(f)
        if warning:
            warnings.append({"file_name": f.file_name, "reason": warning})
        if not chunks:
            continue
        vectors = embed_texts([c.text for c in chunks], is_query=False)
        VECTOR_STORE.upsert_document(f.doc_id, f.modified_time, chunks, vectors)
        synced += 1

    return {
        "synced_files": synced,
        "skipped_unchanged": skipped_unchanged,
        "total_chunks": len(VECTOR_STORE.chunks),
        "warnings": warnings,
    }


@router.post("/ask")
def ask_drive(req: AskRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty")
    if not VECTOR_STORE.chunks:
        raise HTTPException(status_code=400, detail="No documents indexed. Call POST /sync-drive first.")

    q_vec = embed_texts([req.query], is_query=True)[0]
    hits = VECTOR_STORE.search(q_vec, top_k=req.top_k)

    context_blocks = [
        f"[Source: {chunk['file_name']}]\n{chunk['text']}"
        for chunk, _ in hits
    ]
    system_prompt = (
        "You are a helpful assistant answering questions strictly from the provided "
        "company documents. Cite the facts accurately and concisely."
    )
    user_prompt = f"Context:\n\n{'\n\n---\n\n'.join(context_blocks)}\n\nQuestion: {req.query}"
    answer = llm.chat(system_prompt, user_prompt)
    sources = list(dict.fromkeys(chunk["file_name"] for chunk, _ in hits))

    return {"answer": answer, "sources": sources}
