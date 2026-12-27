import pymupdf, pytest
from docmind import document_processor as dp, evaluation as ev
from docmind.retrieval import answer
from docmind.vector_store import build_index
import config

class Fake:
    def documents(self, t): return [[1.0, 0.0]] * len(t)
    def query(self, t): return [1.0, 0.0]

def pdf():
    d = pymupdf.open()
    for i in range(2):
        d.new_page().insert_text((50, 50), f"This is page {i+1}. It has facts.")
    return d.tobytes()

def test_pages_and_chunks():
    chunks = dp.chunk_pages(dp.extract_pages(pdf()), 5, 2)
    assert {c["page"] for c in chunks} == {1, 2}
    assert all(len(c["text"].split()) <= 5 for c in chunks)

def test_rejects_non_pdf():
    with pytest.raises(ValueError):
        dp.extract_pages(b"hello")

def test_pipeline_and_refusal(tmp_path):
    data = pdf()
    col = build_index(data, dp.chunk_pages(dp.extract_pages(data), 50), 50, Fake(), str(tmp_path))
    assert answer(col, Fake(), "q", 3, lambda q, h: "facts")["pages"] == [1, 2]
    assert answer(col, Fake(), "q", 3, lambda q, h: config.NOT_FOUND)["pages"] == []

def test_questions():
    q = ev.load_questions(open("evaluation/test_questions.json", "rb").read())
    assert [sum(x["type"] == t for x in q) for t in ("easy", "difficult", "unanswerable")] == [10, 10, 5]
