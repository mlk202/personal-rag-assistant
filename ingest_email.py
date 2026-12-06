import email
import imaplib
import os
import re
from email.header import decode_header, make_header
from email.utils import parsedate_to_datetime
from html import unescape

import chromadb
from dotenv import load_dotenv

load_dotenv()

EMAIL_ADDRESS = os.getenv("EMAIL_ADDRESS")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD")
IMAP_HOST = "imap.gmail.com"
EMAILS_PER_FOLDER = 200    # last N emails from inbox and from sent
MAX_CHUNKS_PER_EMAIL = 5   # long newsletters should not flood the database
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


# ---------- Helpers ----------
def decode(value):
    """Email headers can be encoded (e.g. Turkish characters). Turn them into normal text."""
    if not value:
        return ""
    return str(make_header(decode_header(value)))


def get_body(message):
    """Return the text of the email. Prefer plain text; fall back to HTML without tags."""
    plain, html = "", ""
    for part in message.walk():
        if part.get_content_maintype() == "multipart" or part.get_filename():
            continue
        payload = part.get_payload(decode=True)
        if not payload:
            continue
        text = payload.decode(part.get_content_charset() or "utf-8", errors="ignore")
        if part.get_content_type() == "text/plain":
            plain += text
        elif part.get_content_type() == "text/html":
            html += text
    if plain.strip():
        return plain
    html = re.sub(r"<(script|style).*?</\1>", " ", html, flags=re.S | re.I)
    return unescape(re.sub(r"<[^>]+>", " ", html))


def get_attachments(message):
    return [decode(part.get_filename()) for part in message.walk() if part.get_filename()]


def split_into_chunks(text):
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + CHUNK_SIZE])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def find_sent_folder(connection):
    """Gmail's 'Sent' folder name depends on the language, so we find it by its \\Sent flag."""
    status, folders = connection.list()
    for folder in folders:
        line = folder.decode(errors="ignore")
        if "\\Sent" in line:
            return line.split(' "/" ')[-1]
    return None


def message_ids_of(connection, numbers, folder):
    """Fetch ONLY the Message-ID header of many emails in one request (fast).
    Returns {email number: our id for that email}."""
    if not numbers:
        return {}
    status, data = connection.fetch(b",".join(numbers), "(BODY.PEEK[HEADER.FIELDS (MESSAGE-ID)])")
    result = {}
    for item in data:
        if isinstance(item, tuple):
            number = item[0].split()[0]
            header = email.message_from_bytes(item[1])
            result[number] = header["Message-ID"] or f"{folder}-{number.decode()}"
    return result


# ---------- Model (loaded only if there are new emails) and database ----------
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


# ---------- Main: connect -> find NEW emails -> read only those -> save ----------
connection = imaplib.IMAP4_SSL(IMAP_HOST)
connection.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
print("Logged in to Gmail")

folders = [("INBOX", "received")]
sent_folder = find_sent_folder(connection)
if sent_folder:
    folders.append((sent_folder, "sent"))

new_total = 0
for folder, direction in folders:
    status, _ = connection.select(folder, readonly=True)
    if status != "OK":
        print("Could not open folder:", folder)
        continue
    status, data = connection.search(None, "ALL")
    email_numbers = data[0].split()[-EMAILS_PER_FOLDER:]

    # Which of these emails are already in the database? (every saved email has chunk 0)
    ids_by_number = message_ids_of(connection, email_numbers, folder)
    candidate_ids = [f"email::{mid}::0" for mid in ids_by_number.values()]
    already = set(collection.get(ids=candidate_ids, include=[])["ids"]) if candidate_ids else set()
    new_numbers = [n for n in email_numbers
                   if f"email::{ids_by_number.get(n, '')}::0" not in already]
    print(f"\nFolder: {folder} ({direction}) - {len(new_numbers)} new of {len(email_numbers)}")

    for number in new_numbers:
        status, message_data = connection.fetch(number, "(RFC822)")
        message = email.message_from_bytes(message_data[0][1])

        try:
            date = parsedate_to_datetime(message["Date"])
        except Exception:
            continue
        sender = decode(message["From"])
        receiver = decode(message["To"])
        subject = decode(message["Subject"])
        attachments = get_attachments(message)
        date_text = date.strftime("%Y-%m-%d %H:%M")

        header = (f"[Email - {direction}] From: {sender} | To: {receiver} | "
                  f"Date: {date_text} | Subject: {subject} | "
                  f"Attachments: {', '.join(attachments) or 'none'}\n")
        chunks = split_into_chunks(get_body(message))[:MAX_CHUNKS_PER_EMAIL] or [""]
        message_id = message["Message-ID"] or f"{folder}-{number.decode()}"

        for i, chunk in enumerate(chunks):
            batch["ids"].append(f"email::{message_id}::{i}")
            batch["documents"].append(header + chunk)
            batch["metadatas"].append({
                "source": "email", "direction": direction,
                "file_name": f"Email: {subject[:50]}",
                "from": sender, "to": receiver, "date": date_text,
                "timestamp": date.timestamp(),
                "attachments": ", ".join(attachments)})
        new_total += 1
        if len(batch["ids"]) >= 64:
            save_batch()

save_batch()
connection.logout()
print(f"\nEmails: {new_total} new")
print("Total chunks in database:", collection.count())
