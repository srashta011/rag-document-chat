from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import uuid
from typing import Iterator

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

from ingest import chunk_pages, extract_pages
from utils import delete_temp_file, save_uploaded_file

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-2"
CHAT_MODEL = "gemini-3.5-flash-lite"


def resolve_api_key(streamlit_secrets=None) -> str | None:
    if streamlit_secrets is not None:
        try:
            for key_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                if key_name in streamlit_secrets and str(streamlit_secrets[key_name]).strip():
                    return str(streamlit_secrets[key_name]).strip()
        except Exception:
            pass

    for key_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(key_name)
        if val and val.strip():
            return val.strip()
    return None


class RAGPipeline:
    def __init__(
        self,
        api_key: str | None = None,
        use_ephemeral_store: bool = True,
        persist_path: str = "./chroma_db",
        collection_name: str = "lexivault_docs",
    ) -> None:
        self.api_key = api_key or resolve_api_key()
        if not self.api_key:
            raise ValueError("Missing GEMINI_API_KEY or GOOGLE_API_KEY.")
        self.client = genai.Client(api_key=self.api_key)
        self.chroma_client = (
            chromadb.EphemeralClient()
            if use_ephemeral_store
            else chromadb.PersistentClient(path=persist_path)
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name=f"{collection_name}_{uuid.uuid4().hex[:8]}"
        )
        self.indexed_hashes: set[str] = set()

    def _embed_single(self, text: str) -> list[float]:
        response = self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
        )
        if not response.embeddings:
            raise RuntimeError("Embedding API returned no embeddings.")
        return list(response.embeddings[0].values)

    def embed_texts(self, texts: list[str], max_workers: int = 4) -> list[list[float]]:
        """Embed each chunk individually in preserved order using a bounded worker pool."""
        if not texts:
            return []
        workers = min(max_workers, len(texts))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self._embed_single, texts))

    def ingest_uploaded_files(self, uploaded_files: list) -> dict:
        indexed_names: list[str] = []
        skipped_names: list[str] = []
        empty_names: list[str] = []
        total_chunks = 0

        for uploaded in uploaded_files:
            file_hash = hashlib.sha256(uploaded.getvalue()).hexdigest()
            if file_hash in self.indexed_hashes:
                skipped_names.append(uploaded.name)
                continue

            temp_path = save_uploaded_file(uploaded)
            try:
                pages = extract_pages(temp_path)
            finally:
                delete_temp_file(temp_path)

            chunk_items = chunk_pages(pages, chunk_size=450, overlap=75)
            if not chunk_items:
                empty_names.append(uploaded.name)
                continue

            texts = [item["text"] for item in chunk_items]
            embeddings = self.embed_texts(texts)
            if len(embeddings) != len(texts):
                raise ValueError(
                    f"Embedding count mismatch: got {len(embeddings)} embeddings for {len(texts)} chunks."
                )

            ids = [f"{file_hash[:12]}-{idx}" for idx in range(len(chunk_items))]
            metadatas = [
                {
                    "source": uploaded.name,
                    "page": item["page"],
                    "chunk_index": idx,
                    "file_hash": file_hash,
                }
                for idx, item in enumerate(chunk_items)
            ]

            self.collection.add(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            self.indexed_hashes.add(file_hash)
            indexed_names.append(uploaded.name)
            total_chunks += len(chunk_items)

        return {
            "files": indexed_names,
            "skipped": skipped_names,
            "empty": empty_names,
            "chunks_added": total_chunks,
        }

    def list_indexed_sources(self) -> list[str]:
        existing = self.collection.get(include=["metadatas"])
        metadatas = existing.get("metadatas") or []
        names: list[str] = []
        for meta in metadatas:
            if meta and meta.get("source") and meta["source"] not in names:
                names.append(meta["source"])
        return names

    def clear_store(self) -> None:
        all_ids = self.collection.get().get("ids") or []
        if all_ids:
            self.collection.delete(ids=all_ids)
        self.indexed_hashes.clear()

    def retrieve(
        self,
        question: str,
        top_k: int = 4,
        selected_files: list[str] | None = None,
    ) -> list[dict]:
        count = self.collection.count()
        if count == 0:
            return []

        q_vector = self._embed_single(question)
        where_filter = None
        if selected_files:
            where_filter = (
                {"source": selected_files[0]}
                if len(selected_files) == 1
                else {"source": {"$in": selected_files}}
            )

        n_results = min(max(1, top_k), count)
        results = self.collection.query(
            query_embeddings=[q_vector],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        passages: list[dict] = []
        for doc, meta, dist in zip(docs, metas, dists):
            meta = meta or {}
            score = round(1.0 / (1.0 + float(dist)), 2) if dist is not None else None
            passages.append(
                {
                    "file": meta.get("source", "Document"),
                    "section": f"Page {meta.get('page', 1)} · Chunk {meta.get('chunk_index', 0) + 1}",
                    "score": score,
                    "snippet": doc,
                }
            )
        return passages

    def stream_answer(
        self,
        question: str,
        top_k: int = 4,
        strict_citations: bool = True,
        selected_files: list[str] | None = None,
        recent_turns: list[dict] | None = None,
    ) -> tuple[Iterator[str] | None, list[dict], str | None]:
        passages = self.retrieve(
            question=question,
            top_k=top_k,
            selected_files=selected_files,
        )
        if not passages:
            return (
                None,
                [],
                "No matching passages found. Upload and index documents in **Document Library** first.",
            )

        context_blocks = [
            f"[{i}] ({p['file']}, {p['section']})\n{p['snippet']}"
            for i, p in enumerate(passages, start=1)
        ]
        context_text = "\n\n---\n\n".join(context_blocks)

        history_text = ""
        if recent_turns:
            formatted = [f"{t['role'].capitalize()}: {t['content']}" for t in recent_turns[-4:]]
            history_text = "Recent Conversation:\n" + "\n".join(formatted) + "\n\n"

        instruction = (
            'Answer strictly using the provided context passages. Cite sources like [1]. If missing from context, reply: "I could not find that information in the indexed documents."'
            if strict_citations
            else "Answer clearly using the provided context passages and cite sources like [1] when helpful."
        )

        prompt = f"""{instruction}

{history_text}Context Passages:
{context_text}

Question:
{question}
"""
        stream = self.client.models.generate_content_stream(
            model=CHAT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2 if strict_citations else 0.5),
        )

        def token_gen() -> Iterator[str]:
            for chunk in stream:
                if chunk.text:
                    yield chunk.text

        return token_gen(), passages, None

Answer based ONLY on the context. If the answer is not in the context, say "I don't have this information."
"""
        model = genai.GenerativeModel("gemini-1.5-pro")
        response = model.generate_content(prompt)
        return response.text
