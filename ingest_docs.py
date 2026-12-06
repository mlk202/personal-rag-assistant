import json
import re
from datetime import datetime
from html import unescape
from pathlib import Path

import chromadb
from docx import Document
from pptx import Presentation
from pypdf import PdfReader

# (folder, also read its sub folders?)
DOCS_FOLDERS = [
    ("data/docs", True),
    (r"C:\Users\Melike\Downloads\Ders_Belgeleri", True),
    (r"C:\Users\Melike\Downloads", False),   # new downloads land here; program folders are not entered
    (r"G:\Drive'ım", True),                  # Google Drive (Drive for desktop): real files in My Drive
]
CHUNK_SIZE = 500      # characters per chunk
CHUNK_OVERLAP = 100   # characters shared between neighbouring chunks
MAX_FILE_MB = 10      # very large files are usually scanned or handwritten PDFs without text
SKIPPED_LIST = Path("data/skipped_files.json")   # files with no readable text: not opened again

# Files that are not course material: they only add noise to the search.
# A file is skipped if its name (lower case) contains any of these parts.
EXCLUDE_NAME_PARTS = [
    " cv", "_cv", "cv.pdf",                                     # CVs
    "installationlog", "gemini-code",                           # logs and scraps
]
# Personal additions (file names of other people, receipts...) live in data/exclude_names.txt,
# one per line. The data folder is not uploaded to GitHub.
try:
    EXCLUDE_NAME_PARTS += [line.strip().lower() for line in
                           Path("data/exclude_names.txt").read_text(encoding="utf-8").splitlines()
                           if line.strip() and not line.startswith("#")]
except FileNotFoundError:
    pass


# ---------- 1) Readers: turn each file type into plain text ----------
def read_pdf(path):
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def read_docx(path):
    document = Document(path)
    return "\n".join(paragraph.text for paragraph in document.paragraphs)


def read_pptx(path):
    presentation = Presentation(path)
    texts = []
    for slide in presentation.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                texts.append(shape.text_frame.text)
    return "\n".join(texts)


def read_txt(path):
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    if "<html" in text[:1000].lower():   # some .md/.txt files are really HTML pages
        text = re.sub(r"<(script|style).*?</\1>", " ", text, flags=re.S | re.I)
        text = unescape(re.sub(r"<[^>]+>", " ", text))
    return text


def read_ipynb(path):
    """Jupyter / Colab notebook: a JSON file of cells. Keep the text of markdown and code cells."""
    notebook = json.loads(Path(path).read_text(encoding="utf-8", errors="ignore"))
    parts = []
    for cell in notebook.get("cells", []):
        source = cell.get("source", "")
        text = "".join(source) if isinstance(source, list) else str(source)
        if text.strip():
            parts.append(text)
    return "\n\n".join(parts)


READERS = {".pdf": read_pdf, ".docx": read_docx, ".pptx": read_pptx,
           ".txt": read_txt, ".md": read_txt, ".ipynb": read_ipynb}


# ---------- 2) Which files to read ----------
def should_skip(path):
    name = path.name.lower()
    if any(part in name for part in EXCLUDE_NAME_PARTS):
        return "not course material"
    if path.stat().st_size > MAX_FILE_MB * 1024 * 1024:
        return "file too large"
    return None


missing_folders = []   # folders that were not reachable this time (their files are kept)


def list_files():
    for folder, recursive in DOCS_FOLDERS:
        if not Path(folder).exists():   # e.g. Google Drive not running: skip it quietly
            missing_folders.append(str(Path(folder)))
            continue
        paths = Path(folder).rglob("*") if recursive else Path(folder).glob("*")
        for path in paths:
            if path.is_file() and path.suffix.lower() in READERS:
                yield path


# ---------- 3) Chunking: split long text into small pieces ----------
def split_into_chunks(text):
    text = re.sub(r"\s+", " ", text).strip()   # PDFs contain many line breaks; join them
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + CHUNK_SIZE]
        if chunk.strip():
            chunks.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


# ---------- 4) Embedding model (loaded only if there is something new) and database ----------
from common import embed   # one shared embedding model, loaded only when needed


database = chromadb.PersistentClient(path="vector_db")
collection = database.get_or_create_collection(
    "personal_data", metadata={"hnsw:space": "cosine"})

# What is already in the database: file path -> (modified time, chunk ids)
stored = {}
existing = collection.get(where={"source": "document"}, include=["metadatas"])
for chunk_id, meta in zip(existing["ids"], existing["metadatas"]):
    entry = stored.setdefault(meta.get("path", ""), {"timestamp": meta.get("timestamp", 0), "ids": []})
    entry["ids"].append(chunk_id)


# Files that had no readable text last time: path -> modified time
try:
    skipped = json.loads(SKIPPED_LIST.read_text(encoding="utf-8"))
except Exception:
    skipped = {}


# ---------- 5) Main loop: only new or changed files are read and embedded ----------
added, unchanged, seen = 0, 0, set()
for file_path in list_files():
    full_path = str(file_path.resolve())
    if should_skip(file_path):
        continue
    seen.add(full_path)

    modified_ts = file_path.stat().st_mtime
    old = stored.get(full_path)
    if old and abs(old["timestamp"] - modified_ts) < 1:
        unchanged += 1   # same file, same modification time: nothing to do
        continue
    if abs(skipped.get(full_path, -10) - modified_ts) < 1:
        unchanged += 1   # had no readable text last time and has not changed since
        continue

    try:
        text = READERS[file_path.suffix.lower()](file_path)
    except Exception as error:
        print("Could not read:", file_path.name, "-", error)
        skipped[full_path] = modified_ts
        continue

    chunks = split_into_chunks(text)
    if not chunks or len(text.strip()) < 50:
        print("No text found, skipped:", file_path.name)
        skipped[full_path] = modified_ts
        continue

    if old:   # the file changed: remove its old chunks first
        collection.delete(ids=old["ids"])

    modified = datetime.fromtimestamp(modified_ts)
    modified_text = modified.strftime("%Y-%m-%d %H:%M")
    header = f"[Document] File: {file_path.name} | Location: {full_path} | Modified: {modified_text}\n"

    # What the LLM reads: header + chunk. What we embed: only file name + chunk
    # (the long folder path and the date would make all chunks look more alike).
    texts = [header + chunk for chunk in chunks]
    vectors = embed([f"passage: {file_path.stem}: {chunk}" for chunk in chunks])
    ids = [f"doc::{full_path}::{i}" for i in range(len(chunks))]
    metadatas = [{"source": "document", "file_name": file_path.name,
                  "path": full_path, "date": modified_text,
                  "timestamp": modified_ts} for _ in chunks]

    collection.upsert(ids=ids, documents=texts, embeddings=vectors, metadatas=metadatas)
    added += 1
    print(f"{'Updated' if old else 'Added'} {len(chunks):3d} chunks: {file_path.name}")

# Files that were deleted (or are now excluded): remove their chunks too
removed = 0
for path, entry in stored.items():
    if any(path.startswith(folder) for folder in missing_folders):
        continue   # its folder (e.g. Google Drive) is offline right now: keep its chunks
    if path not in seen:
        collection.delete(ids=entry["ids"])
        removed += 1
        print("Removed from database:", Path(path).name)

SKIPPED_LIST.parent.mkdir(parents=True, exist_ok=True)
SKIPPED_LIST.write_text(json.dumps(skipped, ensure_ascii=False, indent=1), encoding="utf-8")

print(f"\nDocuments: {added} new or changed, {unchanged} unchanged, {removed} removed")
print("Total chunks in database:", collection.count())
