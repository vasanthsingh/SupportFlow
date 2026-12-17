"""Knowledge base: ingestion (extract -> chunk -> embed -> store) and vector retrieval.

Retrieval goes through one interface, ``VectorSearch.search``. Two implementations:
  * ``AtlasVectorSearch``  - MongoDB Atlas ``$vectorSearch`` (production)
  * ``LocalVectorSearch``  - cosine similarity in NumPy over stored embeddings, for local
                             MongoDB without Atlas Search (small development datasets)
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import re
import time
from typing import Any, Protocol

import numpy as np
from bson import ObjectId
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.operations import SearchIndexModel

from app.agent.planner import detect_injection
from app.db import utcnow
from app.harness.errors import BusinessRuleError, DependencyError, NotFoundError
from app.harness.llm import ResilientLLM

SOURCE_TYPES = ["policy", "faq", "troubleshooting", "product", "shipping", "refund", "general"]
ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf"}
CHUNK_CHARS = 900
CHUNK_OVERLAP = 150


# ---------------------------------------------------------------- extraction & chunking
def extract_text(filename: str, data: bytes) -> str:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise BusinessRuleError(f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")
    if ext == ".pdf":
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(data))
            text = "\n\n".join((page.extract_text() or "") for page in reader.pages[:200])
        except Exception as exc:  # noqa: BLE001 - malformed uploads are user errors
            raise BusinessRuleError(f"Could not read PDF: {exc}") from exc
    else:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise BusinessRuleError("Text files must be UTF-8 encoded") from exc
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)  # strip control characters
    if len(text.strip()) < 20:
        raise BusinessRuleError("Document contains no extractable text")
    return text


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[dict[str, Any]]:
    """Paragraph-aware chunking that remembers the nearest markdown heading."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[dict[str, Any]] = []
    current, section = "", ""
    for para in paragraphs:
        if para.startswith("#"):
            section = para.lstrip("#").strip()[:120]
        if current and len(current) + len(para) + 2 > size:
            chunks.append({"text": current, "section": section})
            current = current[-overlap:] + "\n\n" + para if overlap else para
        else:
            current = f"{current}\n\n{para}" if current else para
        while len(current) > size * 1.5:  # very long paragraph
            chunks.append({"text": current[:size], "section": section})
            current = current[size - overlap:]
    if current:
        chunks.append({"text": current, "section": section})
    return chunks


# ---------------------------------------------------------------- vector search
class VectorSearch(Protocol):
    name: str

    async def search(self, db: AsyncDatabase, vector: list[float], *, k: int, embedding_model: str,
                     source_type: str | None = None) -> list[dict[str, Any]]: ...


class LocalVectorSearch:
    name = "local-cosine"

    async def search(self, db, vector, *, k, embedding_model, source_type=None):
        query: dict[str, Any] = {"embedding_model": embedding_model, "deleted": {"$ne": True}}
        if source_type:
            query["metadata.source_type"] = source_type
        chunks = await db.knowledge_chunks.find(query).to_list(5000)
        if not chunks:
            return []
        matrix = np.array([c["embedding"] for c in chunks], dtype=np.float32)
        q = np.array(vector, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1) * (np.linalg.norm(q) or 1.0)
        scores = (matrix @ q) / np.where(norms == 0, 1.0, norms)
        order = np.argsort(-scores)[:k]
        return [{**chunks[i], "score": float(scores[i])} for i in order]


class AtlasVectorSearch:
    name = "atlas-vector-search"

    def __init__(self, index_name: str) -> None:
        self.index_name = index_name

    def definition(self, dims: int) -> dict[str, Any]:
        return {"fields": [
            {"type": "vector", "path": "embedding", "numDimensions": dims, "similarity": "cosine"},
            {"type": "filter", "path": "embedding_model"},
            {"type": "filter", "path": "metadata.source_type"},
        ]}

    async def ensure_index(self, db, dims: int, wait_s: float = 120) -> str:
        """Create (or resize) the Atlas vectorSearch index, then wait until it is queryable.

        One index has one vector size, so switching embedders (simulation 384-d / Gemini 768-d)
        updates the definition; chunks are re-embedded by ``reindex_all``.
        """
        coll = db.knowledge_chunks
        wanted = self.definition(dims)
        existing = await (await coll.list_search_indexes(self.index_name)).to_list(1)
        if not existing:
            await coll.create_search_index(SearchIndexModel(definition=wanted, name=self.index_name, type="vectorSearch"))
            action = "created"
        elif (existing[0].get("latestDefinition") or {}).get("fields") != wanted["fields"]:
            await coll.update_search_index(self.index_name, wanted)
            action = "updated"
        else:
            action = "unchanged"
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            idx = await (await coll.list_search_indexes(self.index_name)).to_list(1)
            if idx and idx[0].get("queryable") and idx[0].get("status") == "READY":
                return action
            await asyncio.sleep(3)
        raise DependencyError(f"Atlas vector index '{self.index_name}' was not ready after {wait_s:.0f}s")

    async def search(self, db, vector, *, k, embedding_model, source_type=None):
        filt: dict[str, Any] = {"embedding_model": embedding_model}
        if source_type:
            filt["metadata.source_type"] = source_type
        pipeline = [
            {"$vectorSearch": {"index": self.index_name, "path": "embedding", "queryVector": vector,
                               "numCandidates": max(50, k * 10), "limit": k, "filter": filt}},
            {"$addFields": {"score": {"$meta": "vectorSearchScore"}}},
        ]
        return await (await db.knowledge_chunks.aggregate(pipeline)).to_list(k)


# ---------------------------------------------------------------- service
class KnowledgeService:
    def __init__(self, db: AsyncDatabase, llm: ResilientLLM, backend: VectorSearch) -> None:
        self.db = db
        self.llm = llm
        self.backend = backend

    @property
    def embedding_model(self) -> str:
        return self.llm.provider.embedding_model

    async def ensure_vector_index(self, wait_s: float = 120) -> str | None:
        """Atlas only: make sure the vectorSearch index matches the current embedder's dimensions."""
        if not isinstance(self.backend, AtlasVectorSearch):
            return None
        return await self.backend.ensure_index(self.db, self.llm.provider.embedding_dims, wait_s=wait_s)

    async def add_document(self, *, title: str, content: str, source_type: str, policy_code: str | None = None,
                           uploaded_by: str | None = None, filename: str | None = None) -> dict[str, Any]:
        if source_type not in SOURCE_TYPES:
            raise BusinessRuleError(f"source_type must be one of {SOURCE_TYPES}")
        checksum = hashlib.sha256(content.encode()).hexdigest()
        if await self.db.knowledge_documents.find_one({"checksum": checksum, "deleted_at": None}):
            raise BusinessRuleError("An identical document is already indexed")
        if policy_code and await self.db.knowledge_documents.find_one({"policy_code": policy_code}):
            raise BusinessRuleError(f"Policy code {policy_code} already exists")
        now = utcnow()
        doc = {
            "title": title.strip()[:200], "source_type": source_type, "policy_code": policy_code,
            "content": content, "checksum": checksum, "filename": filename, "status": "processing",
            "chunk_count": 0, "embedding_model": self.embedding_model, "uploaded_by": uploaded_by,
            # Uploaded text is untrusted: flag instruction-like content for reviewers.
            "injection_flagged": detect_injection(content), "version": 1,
            "created_at": now, "updated_at": now, "deleted_at": None,
        }
        doc["_id"] = (await self.db.knowledge_documents.insert_one(doc)).inserted_id
        try:
            count = await self._index(doc)
        except Exception as exc:
            await self.db.knowledge_documents.update_one({"_id": doc["_id"]}, {"$set": {"status": "failed", "error": str(exc)[:300]}})
            raise
        await self.db.knowledge_documents.update_one({"_id": doc["_id"]}, {"$set": {"status": "indexed", "chunk_count": count}})
        doc.update(status="indexed", chunk_count=count)
        return doc

    async def _index(self, doc: dict[str, Any]) -> int:
        chunks = chunk_text(doc["content"])
        vectors = await self.llm.embed([f"{doc['title']}\n{c['text']}" for c in chunks], task_type="RETRIEVAL_DOCUMENT")
        await self.db.knowledge_chunks.delete_many({"document_id": doc["_id"]})
        if chunks:
            await self.db.knowledge_chunks.insert_many([
                {"document_id": doc["_id"], "chunk_index": i, "text": c["text"], "embedding": vec,
                 "embedding_model": self.embedding_model,
                 "metadata": {"title": doc["title"], "source_type": doc["source_type"], "policy_code": doc.get("policy_code"), "section": c["section"]},
                 "created_at": utcnow()}
                for i, (c, vec) in enumerate(zip(chunks, vectors, strict=True))
            ])
        return len(chunks)

    async def reindex_all(self) -> int:
        """Re-embed every document (needed after switching embedding models)."""
        total = 0
        async for doc in self.db.knowledge_documents.find({"deleted_at": None}):
            total += await self._index(doc)
            await self.db.knowledge_documents.update_one({"_id": doc["_id"]}, {"$set": {"embedding_model": self.embedding_model, "status": "indexed"}})
        return total

    async def search(self, query: str, *, k: int = 4, source_type: str | None = None, min_score: float = 0.05) -> list[dict[str, Any]]:
        vector = (await self.llm.embed([query], task_type="RETRIEVAL_QUERY"))[0]
        hits = await self.backend.search(self.db, vector, k=k, embedding_model=self.embedding_model, source_type=source_type)
        return [
            {
                "document_id": str(h["document_id"]),
                "title": h["metadata"]["title"],
                "policy_code": h["metadata"].get("policy_code"),
                "source_type": h["metadata"]["source_type"],
                "section": h["metadata"].get("section"),
                "chunk_index": h["chunk_index"],
                "text": h["text"],
                "score": round(float(h["score"]), 4),
                "source": "company knowledge base",
            }
            for h in hits if h["score"] >= min_score
        ]

    async def get_policy(self, policy_code: str) -> dict[str, Any]:
        doc = await self.db.knowledge_documents.find_one({"policy_code": policy_code.upper(), "deleted_at": None})
        if not doc:
            raise NotFoundError(f"Policy {policy_code} not found in the knowledge base")
        return doc

    async def delete(self, document_id: ObjectId) -> None:
        doc = await self.db.knowledge_documents.find_one({"_id": document_id, "deleted_at": None})
        # Soft delete; the policy code is released so a new version can be uploaded.
        res = await self.db.knowledge_documents.update_one(
            {"_id": document_id, "deleted_at": None},
            {"$set": {"deleted_at": utcnow(), "status": "deleted", "policy_code": None,
                      "former_policy_code": doc.get("policy_code") if doc else None}},
        )
        if not res.matched_count:
            raise NotFoundError("Document not found")
        await self.db.knowledge_chunks.delete_many({"document_id": document_id})
