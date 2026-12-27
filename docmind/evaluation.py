"""Evaluation runner and metrics. Times and memory are measured; scores are manual."""
import json
import psutil
import pandas as pd
from docmind.retrieval import answer

def load_questions(raw):
    items = json.loads(raw)
    if not isinstance(items, list) or not 0 < len(items) <= 100 or not all(
            isinstance(q, dict) and isinstance(q.get("question"), str)
            and isinstance(q.get("expected"), str)
            and q.get("type") in ("easy", "difficult", "unanswerable") for q in items):
        raise ValueError("Each item needs question, expected and a valid type.")
    return items

def memory_mb():
    """RAM of this app plus Ollama processes (approximate)."""
    total = psutil.Process().memory_info().rss
    for p in psutil.process_iter(["name", "memory_info"]):
        if "ollama" in (p.info["name"] or "").lower() and p.info["memory_info"]:
            total += p.info["memory_info"].rss
    return round(total / 1024**2)

def run(col, embedder, questions, k, progress=lambda done: None):
    rows = []
    for i, q in enumerate(questions, 1):
        r = answer(col, embedder, q["question"], k)
        rows.append({"type": q["type"], "question": q["question"], "expected": q["expected"],
                     "actual": r["answer"], "pages": ", ".join(map(str, r["pages"])),
                     "retrieved_pages": ", ".join(str(h["page"]) for h in r["hits"]),
                     "seconds": r["seconds"], "memory_mb": memory_mb(),
                     "correctness": None,  # manual: 0, 0.5 or 1
                     "hallucination": True if q["type"] == "unanswerable" and not r["refused"] else None})
        progress(i / len(questions))
    return pd.DataFrame(rows)

def metrics(df):
    """Accuracy and hallucination rate stay blank until EVERY row is reviewed."""
    score = pd.to_numeric(df["correctness"], errors="coerce")
    flags = df["hallucination"]
    return {"Answer accuracy % (manual)": round(score.mean() * 100, 1) if score.notna().all() else None,
            "Hallucination rate % (manual)": round(flags.astype(bool).mean() * 100, 1) if flags.notna().all() else None,
            "Average response s (measured)": round(df["seconds"].mean(), 2),
            "Peak memory MB (measured)": int(df["memory_mb"].max())}

def safe_csv(df):
    """Stop spreadsheet formula injection."""
    risky = lambda v: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
    return df.apply(lambda c: c.map(risky)).to_csv(index=False)
