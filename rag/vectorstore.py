"""Thin wrapper around a persistent local ChromaDB collection."""
import chromadb

from rag.embeddings import embed_texts

COLLECTION_NAME = "documents"


class VectorStore:
    def __init__(self, persist_dir: str, embedding_model: str):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self.embedding_model = embedding_model

    def add_chunks(self, chunks: list[dict]) -> int:
        """Embed and store chunks. Returns number of chunks added."""
        if not chunks:
            return 0
        texts = [c["text"] for c in chunks]
        vectors = embed_texts(texts, self.embedding_model)
        self.collection.add(
            ids=[c["id"] for c in chunks],
            embeddings=vectors,
            documents=texts,
            metadatas=[c["metadata"] for c in chunks],
        )
        return len(chunks)

    def query(self, question: str, top_k: int = 5) -> list[dict]:
        """Retrieve the top_k most relevant chunks for a question."""
        query_vector = embed_texts([question], self.embedding_model)[0]
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
        )
        hits = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]
        for text, meta, dist in zip(docs, metas, dists):
            hits.append({"text": text, "metadata": meta, "distance": dist})
        return hits

    def document_count(self) -> int:
        return self.collection.count()

    def list_sources(self) -> list[str]:
        all_items = self.collection.get()
        sources = {m.get("source") for m in all_items.get("metadatas", []) if m}
        return sorted(sources)

    def delete_source(self, source: str) -> int:
        """Delete all chunks belonging to a given source filename.
        Returns the number of chunks removed (0 if the source wasn't found).
        """
        matches = self.collection.get(where={"source": source})
        ids = matches.get("ids", [])
        if not ids:
            return 0
        self.collection.delete(ids=ids)
        return len(ids)
