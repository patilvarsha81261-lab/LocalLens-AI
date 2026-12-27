# DocMind: on-device document Q&A
Runs on a laptop with Qwen2.5 1.5B (Ollama), bge-small embeddings and ChromaDB. Shows page numbers and passages.

## Run (Windows, Python 3.11/3.12)
Install Ollama (https://ollama.com/download), then:

    ollama pull qwen2.5:1.5b
    py -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m streamlit run app.py

The first run downloads the embedding model (internet needed once).

## Evaluation
Upload the AICTE UG CSE model curriculum PDF, then use Evaluation with my_questions.json.
Scores are manual; response time is measured.

| Setting | Accuracy | Made-up or wrong claims | Avg time |
|---|---|---|---|
| Chunk 220, Top-K 3 | 58% (14.5/25) | 7/25 | 66.2 s |
| Chunk 350, Top-K 3 | 68% (17/25) | 6/25 | 197.2 s |

Response times depend on what else the laptop was doing. The app's memory reading missed part of Ollama, so it is not reported as total memory.

## Three worst failures and next fixes
1. Named a specific person as Head of Department: require the passage to state that exact role.
2. Claimed 100% placement: stricter refusal check.
3. Said ACM published the curriculum: always include title-page details.

## Limitations
Small model, slow on CPU, weak with tables, no follow-up memory. Cited pages are retrieved pages.
