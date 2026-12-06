# Personal RAG Assistant

A local assistant that answers questions from my own **emails (Gmail)**, **Telegram messages** and **documents** (PDF, Word, PowerPoint, notes, Google Drive). It finds the relevant information first and lets an LLM write the answer only from it. If nothing relevant is found, it replies *“Bununla ilgili yeterli veri yok, cevap veremem.”* (“Not enough data about this, I can’t answer.”) instead of making something up.

## How it works

**Indexing** (when data changes)
1. Read documents, emails and Telegram chats
2. Split the text into 500-character chunks (100 characters overlap)
3. Add a header to each chunk (file / sender, receiver, date, attachments)
4. Turn each chunk into a 768-number vector with `intfloat/multilingual-e5-base` (runs locally)
5. Store the vectors in ChromaDB (local)

**Answering** (every question)
1. Query expansion: the question is rewritten in Turkish and English
2. Hybrid search: semantic search per source + name search + “latest” date filter + neighbouring chunks
3. Similarity threshold 0.80: if no chunk passes, the LLM is never called
4. The LLM (Groq, `openai/gpt-oss-120b`) answers only from the given chunks and cites them as [1], [2]

## Files

| File | Purpose |
| --- | --- |
| `ask.py` | Search, threshold and LLM call (the core of the RAG pipeline) |
| `app.py` | Streamlit chat interface with an “update data” button |
| `ingest_docs.py` | Indexes local documents and Google Drive (incremental) |
| `ingest_email.py` | Indexes Gmail inbox and sent mail over IMAP (incremental) |
| `ingest_telegram.py` | Indexes Telegram chats with Telethon (incremental) |
| `update.py` | Runs the three ingest scripts in one process |
| `common.py` | Shared embedding model |

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file (never commit it):

```
GROQ_API_KEY=...
EMAIL_ADDRESS=...
EMAIL_PASSWORD=...        # Gmail app password
TELEGRAM_API_ID=...
TELEGRAM_API_HASH=...
```

Then:

```
python update.py          # index the data
streamlit run app.py      # open the assistant
```

## Privacy

The vector database and the embedding model run locally. Only the question and the few selected chunks are sent to the LLM. Secrets live in `.env`, which is excluded from Git.
