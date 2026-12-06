import re
import time
from datetime import datetime

import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

SIMILARITY_THRESHOLD = 0.80   # below this score a chunk is ignored
TOP_K = 8                     # how many chunks semantic search returns
RECENT_COUNT = 5              # how many newest emails we add for "latest" questions
LLM_MODEL = "openai/gpt-oss-120b"        # writes the final answer
TRANSLATE_MODEL = "openai/gpt-oss-20b"   # small, fast model for translating the question
DEFAULT_RESPONSE = "Bununla ilgili yeterli veri yok, cevap veremem."
SHOW_REASONING = True         # print the model's thinking (useful for debugging)

# Words that tell us the user wants the newest items (time-based question)
RECENCY_WORDS = ["en son", "son gönder", "son gelen", "en yeni", "latest", "most recent", "last", "newest"]
SENT_WORDS = ["gönderdim", "yolladım", "attım", "gönderdiğim", "i sent", "did i send"]
RECEIVED_WORDS = ["gelen", "aldım", "received", "got"]
TELEGRAM_WORDS = ["telegram", "mesaj", "message"]
EMAIL_WORDS = ["mail", "e-posta", "eposta"]
DOC_WORDS = ["dosya", "doküman", "dokuman", "indirdi", "file", "document", "pdf", "slayt"]

# Groq free tier: about 8,000 tokens per minute for gpt-oss-120b (question + context + answer).
MAX_CONTEXT_CHARS = 11000    # how much chunk text we send at most (~3,500-4,000 tokens)
MAX_ANSWER_TOKENS = 2000     # room for the model's thinking + answer

SYSTEM_PROMPT = """You are a personal assistant. Answer ONLY using the information inside <context>.
The context may be in Turkish or English; the question may be in a different language than the context.
Rules:
1. Never use general knowledge, never guess.
2. If the context contains information that answers the question, give that answer (even if it is only partial).
3. Only if NOTHING in the context is related to the question, reply exactly: "{default}"
4. Cite your sources ONLY in the form [1], [2] - never use any other citation style.
5. For date, place and person questions use the header info (File, Location, Modified, From, To, Date).
6. Answer in the same language as the question, short and clear.
7. "[Email - sent]" means the user sent this email; "[Email - received]" means the user received it. For "latest / most recent" questions, compare the Date values and pick the newest.
8. In "[Telegram]" chats, a line like "Me -> X" means the user sent a message to X; "X -> Me" means X sent it to the user.
9. If the question asks about several things (e.g. a person in different projects), check ALL context items and list every match.
10. "Not in" / "without" questions: say that a person is NOT part of something ONLY if the context contains that thing's full member/participant list and the person is missing from it. A document that simply does not mention the person proves nothing - do not list it.
Today's date: {today}"""

TRANSLATE_PROMPT = """Translate the user's question into Turkish and English.
Do NOT answer the question. Return exactly two lines:
TR: <Turkish version>
EN: <English version>"""

embedder = SentenceTransformer("intfloat/multilingual-e5-base")
database = chromadb.PersistentClient(path="vector_db")
collection = database.get_or_create_collection(
    "personal_data", metadata={"hnsw:space": "cosine"})
llm = Groq()


# ---------- 1) Query expansion: same question in Turkish and English ----------
def expand_query(question):
    response = llm.chat.completions.create(
        model=TRANSLATE_MODEL,
        temperature=0,
        messages=[{"role": "system", "content": TRANSLATE_PROMPT},
                  {"role": "user", "content": question}],
    )
    queries = [question]
    for line in response.choices[0].message.content.splitlines():
        line = line.strip()
        if line.startswith(("TR:", "EN:")):
            translated = line[3:].strip()
            if translated and translated not in queries:
                queries.append(translated)
    return queries


 # ---------- 2a) Semantic search: search every source separately, keep the best chunks ----------
SOURCES = ["document", "email", "telegram"]
# best chunks we keep from each source (documents get more room: many similar course files)
PER_SOURCE_K = {"document": 12, "email": 4, "telegram": 4}


def semantic_search(queries):
    best = {}   # chunk id -> best hit for that chunk
    for query in queries:
        query_vector = embedder.encode("query: " + query,
                                       normalize_embeddings=True).tolist()
        for source in SOURCES:
            try:
                results = collection.query(query_embeddings=[query_vector],
                                           n_results=PER_SOURCE_K[source],
                                           where={"source": source})
            except Exception:
                continue   # this source has no data yet
            for chunk_id, text, meta, distance in zip(results["ids"][0],
                                                      results["documents"][0],
                                                      results["metadatas"][0],
                                                      results["distances"][0]):
                similarity = 1 - distance
                if chunk_id not in best or similarity > best[chunk_id]["similarity"]:
                    best[chunk_id] = {"id": chunk_id, "text": text, "meta": meta,
                                      "similarity": similarity, "recent": False}

    hits = sorted(best.values(), key=lambda hit: hit["similarity"], reverse=True)
    balanced = []
    for source in SOURCES:
        balanced += [hit for hit in hits if hit["meta"].get("source") == source][:PER_SOURCE_K[source]]
    return sorted(balanced, key=lambda hit: hit["similarity"], reverse=True)
   


# ---------- 2b) Metadata filter: newest emails / Telegram chats for "latest" questions ----------
def recent_items(question):
    q = question.lower()
    if not any(word in q for word in RECENCY_WORDS):
        return []

    sources = []
    if any(word in q for word in TELEGRAM_WORDS):
        sources.append("telegram")
    if any(word in q for word in EMAIL_WORDS):
        sources.append("email")
    if any(word in q for word in DOC_WORDS):
        sources.append("document")
    if not sources:
        sources = ["email", "telegram"]

    hits = []
    for source in sources:
        where = {"source": source}
        if source == "email":
            if any(word in q for word in SENT_WORDS):
                where = {"$and": [{"source": "email"}, {"direction": "sent"}]}
            elif any(word in q for word in RECEIVED_WORDS):
                where = {"$and": [{"source": "email"}, {"direction": "received"}]}

        # first only the dates (light), then the texts of the newest few
        data = collection.get(where=where, include=["metadatas"])
        items = list(zip(data["ids"], data["metadatas"]))
        if source in ("email", "document"):
            items = [item for item in items if item[0].endswith("::0")]   # one chunk per email / file
        items.sort(key=lambda item: item[1].get("timestamp", 0), reverse=True)
        newest_ids = [chunk_id for chunk_id, _ in items[:RECENT_COUNT]]
        if not newest_ids:
            continue
        full = collection.get(ids=newest_ids, include=["documents", "metadatas"])
        by_id = {chunk_id: (text, meta) for chunk_id, text, meta
                 in zip(full["ids"], full["documents"], full["metadatas"])}
        for chunk_id in newest_ids:   # keep newest-first order
            text, meta = by_id[chunk_id]
            hits.append({"id": chunk_id, "text": text, "meta": meta,
                         "similarity": 0.0, "recent": True})
    return hits


# ---------- 2c) Name search: chunks that literally contain a person's name ----------
NAME_K = 6         # chunks we fetch for every name in the question
NAME_TRUSTED = 2   # the best chunks with the exact name are accepted even below the threshold
MAX_NAME_CHUNKS = 10   # a lower-case word found in more chunks than this is not treated as a name
# Capitalised words that are not names (question words, common words at the start of a sentence)
NOT_NAMES = {"En", "Ne", "Neden", "Nasıl", "Hangi", "Kim", "Kime", "Kimden", "Kimin", "Nerede",
             "Bana", "Benim", "Bu", "Şu", "Son", "Geçen", "Bir", "Bugün", "Dün", "Telegram",
             "Who", "What", "When", "Where", "Which", "How", "Did", "Does", "The", "Is", "Are",
             "Lab", "Final", "Veri", "Data", "Email", "Mail"}


# Turkish case / possessive endings: "ardanın" -> "arda", "yağmurun" -> "yağmur", "zeynep'e" -> "zeynep"
SUFFIXES = ["nın", "nin", "nun", "nün", "dan", "den", "tan", "ten", "yla", "yle", "nda", "nde",
            "ya", "ye", "yı", "yi", "yu", "yü", "da", "de", "ta", "te", "ın", "in", "un", "ün",
            "la", "le", "a", "e", "ı", "i", "u", "ü"]


def turkish_capitalize(word):
    first = {"i": "İ", "ı": "I"}.get(word[0], word[0].upper())
    return first + word[1:]


def count_in_data(text):
    """How many chunks contain this exact text (case-sensitive)."""
    try:
        return len(collection.get(where_document={"$contains": text}, include=[])["ids"])
    except Exception:
        return 0


def looks_like_name(word):
    """A name appears in the data mostly with a capital letter ('Arda'), an ordinary word mostly in
    lower case ('proje'). We compare the two counts. Whole words only, so 'Farkl' inside 'Farklı'
    does not count. (Comparing counts also handles phrases like 'ard arda'.)"""
    name = turkish_capitalize(word)
    as_name = sum(count_in_data(name + end) for end in (" ", ",", ".", "'", "’"))
    as_word = count_in_data(" " + word + " ")
    # A person's name is rare and almost always capitalised. Words like 'Projesi' are capitalised
    # in many titles ("Oyun Tasarımı Projesi"), so they appear in too many chunks to be a name.
    return 0 < as_name <= MAX_NAME_CHUNKS and as_name > 2 * as_word


def extract_names(question):
    """Finds person names in the question, even if the user typed them in lower case.
    'Arda'nın' -> 'Arda', 'ardanın' -> 'Arda'."""
    names = []
    for word in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]+(?:['’][a-zçğıöşü]+)?", question):
        base = re.split(r"['’]", word)[0]
        if base[:1].isupper():                      # already capitalised -> trust it
            if base not in NOT_NAMES and base not in names:
                names.append(base)
            continue
        lower = base.lower()
        candidates = [lower] + [lower[:-len(s)] for s in SUFFIXES
                                if lower.endswith(s) and len(lower) - len(s) >= 3]
        for candidate in candidates:
            name = turkish_capitalize(candidate)
            if name in NOT_NAMES or name in names:
                continue
            if looks_like_name(candidate):
                names.append(name)
                break
    return names


def name_search(question):
    """Fetch every chunk that contains a name from the question and score it ourselves.
    (Vectors are normalised, so the dot product IS the cosine similarity.)"""
    names = extract_names(question)
    print("  Names found in question:", names)
    if not names:
        return []
    question_vector = embedder.encode("query: " + question, normalize_embeddings=True)
    hits = []
    for name in names:
        data = collection.get(where_document={"$contains": name},
                              include=["documents", "metadatas", "embeddings"])
        scored = []
        for chunk_id, text, meta, vector in zip(data["ids"], data["documents"],
                                                data["metadatas"], data["embeddings"]):
            similarity = float(sum(a * b for a, b in zip(question_vector, vector)))
            scored.append({"id": chunk_id, "text": text, "meta": meta,
                           "similarity": similarity, "recent": False})
        scored.sort(key=lambda hit: hit["similarity"], reverse=True)
        for hit in scored[:NAME_TRUSTED]:
            hit["trusted_name"] = True   # exact name match: accepted even below the threshold
        print(f"  '{name}' appears in {len(scored)} chunks")
        hits += scored[:NAME_K]
    return hits


# ---------- 2d) Context expansion: also send the chunks right before / after a document hit ----------
NEIGHBOR_HITS = 4   # for how many document hits we add the neighbouring chunks


def add_neighbors(hits):
    """Information is sometimes split over two chunks (e.g. project name in chunk 0, room in chunk 1).
    For the first NEIGHBOR_HITS document hits (the list is already in priority order) we add
    chunk i-1 and i+1 of the same file, right next to their parent."""
    seen = {hit["id"] for hit in hits}
    expanded, done = [], 0
    for hit in hits:
        expanded.append(hit)
        if done >= NEIGHBOR_HITS or hit["meta"].get("source") != "document" or hit.get("recent"):
            continue
        done += 1
        prefix, index = hit["id"].rsplit("::", 1)
        neighbor_ids = [f"{prefix}::{int(index) + step}" for step in (-1, 1) if int(index) + step >= 0]
        neighbor_ids = [chunk_id for chunk_id in neighbor_ids if chunk_id not in seen]
        if not neighbor_ids:
            continue
        data = collection.get(ids=neighbor_ids, include=["documents", "metadatas"])
        for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
            expanded.append({"id": chunk_id, "text": text, "meta": meta,
                             "similarity": hit["similarity"], "recent": False, "neighbor": True})
            seen.add(chunk_id)
    return expanded


def fit_budget(hits, max_chars):
    """Keep chunks in priority order until the text budget is used up."""
    kept, used = [], 0
    for hit in hits:
        if used + len(hit["text"]) > max_chars and kept:
            break
        kept.append(hit)
        used += len(hit["text"])
    return kept


def call_llm(system, question, hits):
    """Send the question; on 'too large' retry with fewer chunks, on rate limit wait and retry."""
    budget = MAX_CONTEXT_CHARS
    for attempt in range(4):
        used_hits = fit_budget(hits, budget)
        context = "\n\n---\n\n".join(
            f"[{i}] {hit['text']}" for i, hit in enumerate(used_hits, 1))
        try:
            response = llm.chat.completions.create(
                model=LLM_MODEL,
                temperature=0,
                max_tokens=MAX_ANSWER_TOKENS,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": f"<context>\n{context}\n</context>\n\nQuestion: {question}"},
                ],
            )
            return response.choices[0].message, used_hits
        except Exception as error:
            status = getattr(error, "status_code", None)
            if status == 413:            # request too large: send less context
                budget = int(budget * 0.6)
                print(f"  Request too large, retrying with {budget} characters of context")
            elif status == 429:          # too many requests this minute: wait a little
                print("  Rate limit reached, waiting 15 seconds...")
                time.sleep(15)
            else:
                raise
    return None, []


# ---------- 3) Threshold + LLM ----------
def ask_with_sources(question):
    """Returns (answer, list of chunks that were sent to the LLM)."""
    queries = expand_query(question)
    print("\n  Search queries:", queries)

    semantic_hits = semantic_search(queries)
    recent_hits = recent_items(question)
    name_hits = name_search(question)

    print("  Search results (+ = passed the threshold, R = newest item, N = contains the name):")
    for hit in recent_hits:
        print(f"   R  {hit['meta'].get('date', '')}  {hit['meta'].get('file_name', '')}")
    for hit in semantic_hits:
        mark = "+" if hit["similarity"] >= SIMILARITY_THRESHOLD else " "
        print(f"   {mark}  {hit['similarity']:.3f}  {hit['meta'].get('file_name', '')}")
    for hit in name_hits:
        print(f"   N  {hit['similarity']:.3f}  {hit['meta'].get('file_name', '')}")

    # Priority order: newest items, exact-name chunks, best semantic hits, other name hits.
    # Recent items and the best exact-name chunks are accepted even below the threshold;
    # other name hits get a small tolerance (0.05); semantic hits must pass the threshold.
    trusted = sorted([hit for hit in name_hits if hit.get("trusted_name")],
                     key=lambda hit: -hit["similarity"])
    others = [hit for hit in name_hits if not hit.get("trusted_name")]
    candidates = ([(hit, 0.0) for hit in recent_hits]
                  + [(hit, 0.0) for hit in trusted]
                  + [(hit, SIMILARITY_THRESHOLD) for hit in semantic_hits]
                  + [(hit, SIMILARITY_THRESHOLD - 0.05) for hit in others])
    good_hits, used_ids = [], set()
    for hit, minimum in candidates:
        if hit["similarity"] >= minimum and hit["id"] not in used_ids:
            good_hits.append(hit)
            used_ids.add(hit["id"])
    if not good_hits:
        return DEFAULT_RESPONSE, []

    good_hits = add_neighbors(good_hits)
    system = SYSTEM_PROMPT.format(default=DEFAULT_RESPONSE,
                                  today=datetime.now().strftime("%Y-%m-%d"))
    message, good_hits = call_llm(system, question, good_hits)
    if message is None:
        return ("Şu an yapay zeka servisinin dakikalık sınırı doldu. "
                "Lütfen yarım dakika sonra tekrar sor."), []
    if SHOW_REASONING:
        print("\n  [model reasoning]:", getattr(message, "reasoning", None))
    answer = message.content or ""
    if not answer.strip():   # the model used all its tokens for thinking
        return "Cevap üretilemedi, soruyu biraz daha kısa sorup tekrar dener misin?", []
    # Some models write citations like 【7】 or 【1†L1-L2】 - turn them into [7] / [1]
    answer = re.sub(r"【(\d+)[^】]*】", r"[\1]", answer)
    if DEFAULT_RESPONSE.rstrip(".") in answer:
        return DEFAULT_RESPONSE, []   # model found nothing useful -> no sources to show
    return answer, good_hits


def ask(question):
    answer, _ = ask_with_sources(question)
    return answer


# ---------- 4) Chat loop (runs only with "python ask.py", not when app.py imports this file) ----------
if __name__ == "__main__":
    while True:
        question = input("\nSoru (cikmak icin q): ")
        if question.strip().lower() == "q":
            break
        print("\nCevap:", ask(question))