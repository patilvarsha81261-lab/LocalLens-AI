"""ChromaDB storage. An already indexed PDF is reused."""
import hashlib
import chromadb
from chromadb.config import Settings
import config

def build_index(data, chunks, size, embedder, path=config.CHROMA_DIR):
    client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
    name = f"doc_{hashlib.sha256(data).hexdigest()[:32]}_{size}"
    col = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"}, embedding_function=None)
    if col.count() != len(chunks):
        for start in range(0, len(chunks), 64):
            batch = chunks[start:start + 64]
            col.upsert(ids=[str(start + i) for i in range(len(batch))],
                       documents=[c["text"] for c in batch],
                       metadatas=[{"page": c["page"]} for c in batch],
                       embeddings=embedder.documents([c["text"] for c in batch]))
    return col
