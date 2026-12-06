import os
import subprocess
import sys
from pathlib import Path

import chromadb
import streamlit as st

# Importing ask.py loads the embedding model, the vector database and the Groq client once.
import ask
from ask import DEFAULT_RESPONSE, SIMILARITY_THRESHOLD, ask_with_sources

PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_LABELS = {"document": "📄 Doküman", "email": "📧 E-posta", "telegram": "💬 Telegram"}

st.set_page_config(page_title="Kişisel Asistan", page_icon="🤖")
st.title("🤖 Kişisel RAG Asistanı")
st.caption("E-postalarım, Telegram mesajlarım ve ders dokümanlarım üzerinden cevap verir. "
           "Veride olmayan bir şeyi uydurmaz.")


# ---------- Updating the data from inside the app ----------
def reload_database():
    """The ingest scripts write to the database from another process. Open it again,
    so this app sees the new chunks without a restart."""
    try:
        from chromadb.api.client import SharedSystemClient
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass
    ask.database = chromadb.PersistentClient(path=str(PROJECT_DIR / "vector_db"))
    ask.collection = ask.database.get_or_create_collection(
        "personal_data", metadata={"hnsw:space": "cosine"})


def update_data():
    """Run update.py (all three ingest scripts in one process) and show its progress live."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    summary = []
    with st.status("Veriler güncelleniyor...", expanded=True) as status:
        process = subprocess.Popen([sys.executable, "update.py"], cwd=PROJECT_DIR, env=env,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace")
        for line in process.stdout:
            line = line.strip()
            if line.startswith("==="):
                st.write(f"**{line.strip('= ')}** okunuyor...")
            elif line.startswith(("Documents:", "Emails:", "Telegram:", "All done")) or "FAILED" in line:
                st.write(line)
                summary.append(("❌ " if "FAILED" in line else "✅ ") + line.lstrip("- "))
        process.wait()
        reload_database()
        ok = process.returncode == 0
        status.update(label="Güncelleme bitti" if ok else "Bazı kaynaklar güncellenemedi",
                      state="complete" if ok else "error")
    st.session_state.update_summary = summary
    st.rerun()   # redraw the sidebar so the counts show the new numbers


# ---------- Sidebar: what is inside the database ----------
with st.sidebar:
    st.header("Veritabanı")
    for source, label in SOURCE_LABELS.items():
        count = len(ask.collection.get(where={"source": source}, include=[])["ids"])
        st.metric(label, f"{count} parça")

    st.divider()
    st.subheader("Verileri güncelle")
    st.caption("Yeni mailleri, Telegram mesajlarını ve dosyaları ekler. Birkaç dakika sürebilir.")
    if st.button("🔄 Verileri güncelle", use_container_width=True):
        update_data()
    for line in st.session_state.get("update_summary", []):
        st.caption(line)

    st.divider()
    st.write(f"Benzerlik eşiği: **{SIMILARITY_THRESHOLD}**")
    st.write("Eşiği geçen parça yoksa cevap:")
    st.info(DEFAULT_RESPONSE)
    if st.button("Sohbeti temizle"):
        st.session_state.messages = []


def show_sources(sources):
    """Small expandable list under an answer: which chunks were sent to the LLM."""
    with st.expander(f"Kaynaklar ({len(sources)})"):
        for i, hit in enumerate(sources, 1):
            meta = hit["meta"]
            label = SOURCE_LABELS.get(meta.get("source"), meta.get("source", ""))
            if hit.get("recent"):
                score = "en yeni kayıt"
            elif hit.get("neighbor"):
                score = "komşu parça"
            else:
                score = f"benzerlik {hit['similarity']:.3f}"
            st.markdown(f"**[{i}]** {label} · {meta.get('file_name', '')} · "
                        f"{meta.get('date', '')} · _{score}_")


# ---------- Chat history ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])


# ---------- New question ----------
question = st.chat_input("Sorunu yaz... (Türkçe veya İngilizce)")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Verilerinde arıyorum..."):
            answer, sources = ask_with_sources(question)
        st.markdown(answer)
        if sources:
            show_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
