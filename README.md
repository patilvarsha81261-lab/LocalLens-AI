# DocMind: Local AI Document Intelligence Assistant
Ask questions about a PDF. Inference and embeddings run on your laptop; no API keys.

## Architecture
PDF -> PyMuPDF -> cleaning -> sentence chunks (with page) -> bge-small (FastEmbed/ONNX) -> ChromaDB
Question -> embedding -> top-K search -> Qwen2.5 1.5B (Ollama) -> answer + pages from metadata

## Features and stack
Python 3.11/3.12, Streamlit, PyMuPDF, FastEmbed, ChromaDB, Ollama. Upload, document info, chat history, source pages, passage viewer, 25-question evaluation, metrics comparison.

## Install (Windows 10/11)
1. Install Python 3.11 or 3.12 from python.org (tick "Add to PATH").
2. Install Ollama from https://ollama.com/download, then run `ollama pull qwen2.5:1.5b`.
3. In the DocMind folder (PowerShell):

       py -m venv .venv
       .venv\Scripts\python -m pip install -r requirements.txt
       .venv\Scripts\python -m streamlit run app.py

The first run downloads the embedding model (internet needed once). Open http://127.0.0.1:8501.

## Evaluation
1. Download the public NIST AI RMF 1.0 (over 40 pages): https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf
2. Check the expected answers in evaluation/test_questions.json against the PDF. They were written from memory.
3. Upload it, choose chunk 220 / Top-K 3, run. Change to 350 (keep Top-K 3 to isolate one change) and run again.
4. Score each row (1 correct, 0.5 partial, 0 wrong). For unanswerable questions a refusal is correct. Mark hallucination if any claim is unsupported by the passages.
5. Open Performance for the before-and-after table. Download each CSV (saved by your browser).

Response time and memory are measured; accuracy and hallucination are your manual judgement. Results are lost when the browser session ends.

## University scoring
university_scoring_template.csv: five criteria, 0-20 each (0 no public evidence found after research, 10 some, 20 strong and documented). Leave unresearched cells blank. Cite official, NIRF, UGC or NAAC pages. Confirm each institution's private or deemed status with UGC. Total and Rank are spreadsheet formulas.

## Troubleshooting
- Cannot answer: start Ollama, check `ollama list`.
- Slow or out of memory: close other apps, use Top-K 3.
- Always "could not find": lower MIN_SIMILARITY in config.py.
- Scanned PDF: run OCR first.

## Limitations
Each question is independent (no follow-up memory). A small model can be wrong, so read the passages. Page numbers are PDF positions, which may differ from printed ones. Cited pages are those retrieved, not proof that each was used. Tables and images are handled poorly. Uploaded text is stored in data/chroma; delete that folder to erase it.

## Security
Bound to localhost, XSRF protection on, no login (single user). Do not expose it to a network. Streamlit does not let this app set CSP/HSTS headers.
Before sharing: `pip install pip-audit`, `pip-audit -r requirements.txt`, and `gitleaks dir .`
