"""Local ONNX embeddings (no PyTorch, so it fits 8 GB RAM)."""
import config

class Embedder:
    def __init__(self):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(config.EMBED_MODEL, cache_dir="data/models")

    def documents(self, texts):
        return [v.tolist() for v in self.model.embed(texts, batch_size=16)]

    def query(self, text):
        return next(iter(self.model.query_embed(text))).tolist()
