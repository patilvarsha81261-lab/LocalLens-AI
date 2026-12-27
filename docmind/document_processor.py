"""PDF text extraction, cleaning and sentence-aware chunking."""
import re
import pymupdf
import config

def clean_text(text):
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # join hyphenated line breaks
    return re.sub(r"\s+", " ", text.replace("\x00", "")).strip()

def extract_pages(data):
    """Return [(page_number, text)]. Page numbers are PDF positions, starting at 1."""
    if len(data) > config.MAX_FILE_MB * 1024 * 1024 or not data.startswith(b"%PDF"):
        raise ValueError("Upload a valid PDF under the size limit.")
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass or doc.page_count > config.MAX_PAGES:
            raise ValueError("PDF is password protected or has too many pages.")
        pages = [(i, clean_text(p.get_text(sort=True))) for i, p in enumerate(doc, 1)]
    if not any(text for _, text in pages):
        raise ValueError("No selectable text found. Scanned PDFs need OCR first.")
    return pages

def chunk_pages(pages, size, overlap=config.OVERLAP_WORDS):
    """Chunks never cross a page, so every citation has one exact page."""
    chunks = []
    for number, text in pages:
        sentences = []
        for s in re.split(r"(?<=[.!?])\s+", text):
            words = s.split()  # very long "sentences" (tables) are split
            sentences += [words[i:i + size] for i in range(0, len(words), size)]
        current, fresh = [], False
        for s in sentences:
            if fresh and sum(map(len, current)) + len(s) > size:
                chunks.append({"page": number, "text": " ".join(w for x in current for w in x)})
                keep, total = [], 0
                for old in reversed(current):  # overlap: repeat last whole sentences
                    total += len(old)
                    if total > overlap or total + len(s) > size:
                        break
                    keep.insert(0, old)
                current, fresh = keep, False
            current.append(s)
            fresh = True
        if fresh:
            chunks.append({"page": number, "text": " ".join(w for x in current for w in x)})
    return chunks
