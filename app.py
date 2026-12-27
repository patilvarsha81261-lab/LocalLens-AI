import logging
import time
from pathlib import Path
import pandas as pd
import streamlit as st
import config
from docmind import document_processor as dp, evaluation as ev
from docmind.embeddings import Embedder
from docmind.retrieval import answer
from docmind.vector_store import build_index

st.set_page_config(page_title="DocMind", layout="wide")
state = st.session_state
for key, value in {"doc": None, "chat": [], "runs": {}, "reviews": {}, "last": 0.0}.items():
    state.setdefault(key, value)

@st.cache_resource(show_spinner="Loading embedding model (downloads once)")
def embedder():
    return Embedder()

def fail(error):
    logging.exception("DocMind error")
    st.error(str(error) if isinstance(error, ValueError) else
             "That did not work. Check that Ollama is running and the model is pulled.")

@st.cache_resource(max_entries=4, show_spinner="Indexing document")
def index(data, size):
    pages = dp.extract_pages(data)
    chunks = dp.chunk_pages(pages, size)
    return build_index(data, chunks, size, embedder()), pages, len(chunks)

def sources(result):
    if not result["refused"]:
        st.caption(f"Source: {state.doc['name']}, retrieved PDF pages {', '.join(map(str, result['pages']))}")
    if result["hits"]:
        with st.expander("Retrieved passages"):
            for h in result["hits"]:
                st.text(f"Page {h['page']} | similarity {h['score']}\n")
                st.text(h["text"])
    st.caption(f"{result['seconds']} s")

st.sidebar.title("DocMind")
view = st.sidebar.radio("Go to", ["Chat", "Document", "Evaluation", "Performance"])
upload = st.sidebar.file_uploader("Upload a PDF", type="pdf")
size = st.sidebar.selectbox("Chunk size (words)", [220, 350])
k = st.sidebar.selectbox("Top-K passages", [3, 5])
if upload:
    data = upload.getvalue()
    try:
        col, pages, count = index(data, size)
        if not state.doc or state.doc["data"] != data:
            state.chat, state.runs, state.reviews = [], {}, {}
        state.doc = {"name": upload.name, "data": data, "col": col, "pages": pages, "chunks": count}
    except Exception as e:
        state.doc = None
        fail(e)
else:
    state.doc = None
    state.chat, state.runs, state.reviews = [], {}, {}

doc = state.doc
st.header(view)
if not doc:
    st.info("Upload a text-based PDF in the sidebar to begin.")
elif view == "Chat":
    for item in state.chat:
        st.chat_message("user").text(item["question"])
        with st.chat_message("assistant"):
            st.text(item["answer"])
            sources(item)
    question = st.chat_input("Ask about this document", max_chars=config.MAX_QUESTION_CHARS)
    if question:
        if time.time() - state.last < config.COOLDOWN_SECONDS:
            st.warning("Please wait a few seconds, then ask again.")
        else:
            try:
                with st.spinner("Answering on your CPU"):
                    result = answer(doc["col"], embedder(), question, k)
                state.chat.append({"question": question, **result})
                state.last = time.time()
                st.rerun()
            except Exception as e:
                fail(e)
elif view == "Document":
    st.text(doc["name"])
    a, b, c = st.columns(3)
    a.metric("Pages", len(doc["pages"]))
    b.metric("Words", sum(len(t.split()) for _, t in doc["pages"]))
    c.metric("Chunks", doc["chunks"])
    if len(doc["pages"]) < 40:
        st.warning("The assignment asks for a document of at least 40 pages.")
    number = st.number_input("Preview page", 1, len(doc["pages"]))
    st.text(doc["pages"][number - 1][1] or "(no text on this page)")
elif view == "Evaluation":
    st.write("The sample questions are for NIST AI RMF 1.0. For another PDF, upload your own JSON.")
    custom = st.file_uploader("Question set (optional)", type="json")
    label = f"chunk {size}, top-K {k}"
    if st.button(f"Run evaluation: {label}"):
        try:
            raw = custom.getvalue() if custom else Path("evaluation/test_questions.json").read_bytes()
            bar = st.progress(0.0)
            state.runs[label] = ev.run(doc["col"], embedder(), ev.load_questions(raw), k, bar.progress)
        except Exception as e:
            fail(e)
    for name, df in state.runs.items():
        st.subheader(name)
        st.caption("Review each row: set correctness, then choose whether it hallucinated.")
        view_df = df.assign(hallucination=df["hallucination"].map({True: "yes", False: "no"}))
        edited = st.data_editor(view_df, key=name, disabled=[c for c in df if c not in ("correctness", "hallucination")],
            column_config={"correctness": st.column_config.SelectboxColumn(options=[0.0, 0.5, 1.0]),
                           "hallucination": st.column_config.SelectboxColumn(options=["yes", "no"])})
        state.reviews[name] = edited  # keep the run itself unchanged so edits persist
        st.download_button("Download CSV", ev.safe_csv(edited), f"{name}.csv".replace(" ", "_").replace(",", ""), key="d" + name)
else:
    if not state.runs:
        st.info("Run an evaluation first. Run a second configuration to compare.")
    else:
        table = {}
        for name, df in state.runs.items():
            scored = df
            if name in state.reviews:
                review = state.reviews[name]
                scored = df.assign(correctness=review["correctness"],
                                   hallucination=review["hallucination"].map({"yes": True, "no": False}))
            table[name] = ev.metrics(scored)
        st.subheader("Before and after")
        st.dataframe(pd.DataFrame(table))
        st.caption("Blank means manual review is incomplete. The first run is the baseline.")
