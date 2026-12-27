"""Semantic retrieval and the RAG answer pipeline."""
import time
import config
from docmind import local_llm

def retrieve(col, embedder, question, k):
    r = col.query(query_embeddings=[embedder.query(question)], n_results=min(k, col.count()))
    return [{"text": t, "page": m["page"], "score": round(1 - d, 3)}
            for t, m, d in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]

def answer(col, embedder, question, k, generate=local_llm.generate):
    question = question.strip()
    if not 0 < len(question) <= config.MAX_QUESTION_CHARS:
        raise ValueError("Enter a question of 1 to 500 characters.")
    start = time.perf_counter()
    hits = [h for h in retrieve(col, embedder, question, k) if h["score"] >= config.MIN_SIMILARITY]
    text = generate(question, hits) if hits else config.NOT_FOUND
    low = text.lower()
    refused = not text or config.NOT_FOUND.lower() in low or any(
        p + " in the context" in low or p + " in the provided context" in low
        for p in ("not specified", "not mentioned", "not provided", "not stated"))
    # Citations come from retrieval metadata, never from the model's text.
    return {"answer": config.NOT_FOUND if refused else text, "hits": hits, "refused": refused,
            "pages": [] if refused else sorted({h["page"] for h in hits}),
            "seconds": round(time.perf_counter() - start, 2)}