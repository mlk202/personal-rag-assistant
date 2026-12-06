import json
import os
from collections import defaultdict
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from telethon.sync import TelegramClient

load_dotenv()

API_ID = int(os.getenv("TELEGRAM_API_ID"))
API_HASH = os.getenv("TELEGRAM_API_HASH")
CHAT_LIMIT = 20            # how many recent chats we read
MESSAGES_PER_CHAT = 200    # how many recent messages per chat
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
STATE_FILE = Path("data/telegram_state.json")   # chat id -> id of the newest message we saw


# ---------- Helpers ----------
def split_into_chunks(text):
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + CHUNK_SIZE])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def sender_name(message, chat_name, is_private):
    """Who wrote this message? 'Me' for my own messages."""
    if message.out:
        return "Me"
    if is_private:
        return chat_name
    sender = message.sender
    if sender is None:
        return chat_name
    full_name = " ".join(filter(None, [getattr(sender, "first_name", None),
                                       getattr(sender, "last_name", None)]))
    return full_name or getattr(sender, "title", None) or "Unknown"


def file_description(message):
    """Name of the file attached to the message, if any."""
    if not message.file:
        return None
    if message.file.name:
        return message.file.name
    return "photo" if message.photo else (message.file.mime_type or "file")


# ---------- Model (loaded only if there is something new) and database ----------
from common import embed   # one shared embedding model, loaded only when needed


database = chromadb.PersistentClient(path="vector_db")
collection = database.get_or_create_collection(
    "personal_data", metadata={"hnsw:space": "cosine"})

batch = {"ids": [], "documents": [], "metadatas": []}


def save_batch():
    if not batch["ids"]:
        return
    vectors = embed(["passage: " + t for t in batch["documents"]])
    collection.upsert(ids=batch["ids"], documents=batch["documents"],
                      embeddings=vectors, metadatas=batch["metadatas"])
    print(f"  Saved {len(batch['ids'])} chunks")
    for key in batch:
        batch[key].clear()


# ---------- Main: log in -> read chats -> save only NEW days (and the latest day) ----------
client = TelegramClient("telegram_session", API_ID, API_HASH)
client.start()   # first time only: asks for your phone number and the login code
print("Logged in to Telegram")

try:
    state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
except Exception:
    state = {}

new_days, skipped_chats = 0, 0
for dialog in client.iter_dialogs(limit=CHAT_LIMIT):
    chat_name = dialog.name or "Unknown chat"
    is_private = dialog.is_user

    # The chat list already tells us the newest message of each chat.
    # Same newest message as last time = nothing new in this chat: don't download its messages.
    newest_id = dialog.message.id if dialog.message else 0
    if state.get(str(dialog.id)) == newest_id:
        skipped_chats += 1
        continue
    state[str(dialog.id)] = newest_id

    days = defaultdict(list)       # "2026-11-28" -> list of message lines
    day_files = defaultdict(list)  # "2026-11-28" -> list of file names
    day_time = {}                  # "2026-11-28" -> timestamp of the newest message

    for message in client.iter_messages(dialog, limit=MESSAGES_PER_CHAT):
        file_name = file_description(message)
        if not message.text and not file_name:
            continue

        local_date = message.date.astimezone()
        day = local_date.strftime("%Y-%m-%d")
        sender = sender_name(message, chat_name, is_private)
        receiver = chat_name if message.out else "Me"

        line = f"[{local_date.strftime('%H:%M')}] {sender} -> {receiver}:"
        if file_name:
            line += f" (File: {file_name})"
            day_files[day].append(file_name)
        if message.text:
            line += " " + message.text.replace("\n", " ")

        days[day].append(line)
        day_time[day] = max(day_time.get(day, 0), local_date.timestamp())

    if not days:
        continue

    # A day is (re)saved only if it is new, or if it has messages newer than what is stored.
    candidate_ids = [f"telegram::{dialog.id}::{day}::0" for day in days]
    stored = collection.get(ids=candidate_ids, include=["metadatas"])
    stored_time = {chunk_id: meta.get("timestamp", 0)
                   for chunk_id, meta in zip(stored["ids"], stored["metadatas"])}
    todo = [day for day in days
            if day_time[day] > stored_time.get(f"telegram::{dialog.id}::{day}::0", 0) + 1]
    if not todo:
        continue

    for day in todo:
        lines = days[day]
        lines.reverse()   # Telegram gives newest first; we want oldest first
        files = ", ".join(day_files[day]) or "none"
        header = f"[Telegram] Chat: {chat_name} | Date: {day} | Files: {files}\n"

        # remove that day's old chunks first (the day may now have more messages)
        collection.delete(where={"$and": [{"source": "telegram"}, {"chat": chat_name}, {"date": day}]})
        for i, chunk in enumerate(split_into_chunks("\n".join(lines))):
            batch["ids"].append(f"telegram::{dialog.id}::{day}::{i}")
            batch["documents"].append(header + chunk)
            batch["metadatas"].append({
                "source": "telegram", "file_name": f"Telegram: {chat_name}",
                "chat": chat_name, "date": day,
                "timestamp": day_time[day], "files": files})
        if len(batch["ids"]) >= 64:
            save_batch()
    new_days += len(todo)
    print(f"Chat: {chat_name} - {len(todo)} day(s) updated")

save_batch()
client.disconnect()
STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
STATE_FILE.write_text(json.dumps(state), encoding="utf-8")
print(f"\nTelegram: {new_days} day(s) updated, {skipped_chats} chat(s) unchanged")
print("Total chunks in database:", collection.count())
