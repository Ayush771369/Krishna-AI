import json
import chromadb  # type: ignore
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction  # type: ignore


# ============================================================
# CONFIG
# ============================================================

DB_PATH = "backend/db"
COLLECTION_NAME = "gita"


# ============================================================
# EMBEDDING MODEL
# ============================================================

embedding_function = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)


# ============================================================
# CONNECT TO CHROMA
# ============================================================

client = chromadb.PersistentClient(path=DB_PATH)


# ============================================================
# DELETE OLD COLLECTION
# ============================================================

try:
    client.delete_collection(name=COLLECTION_NAME)
    print(f"Deleted old collection: {COLLECTION_NAME}")
except Exception:
    print(f"No existing collection named '{COLLECTION_NAME}' found.")


# ============================================================
# CREATE FRESH COLLECTION
# ============================================================

collection = client.create_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_function
)


# ============================================================
# LOAD DATA
# ============================================================

with open("backend/data/translation.json", "r", encoding="utf-8") as f:
    translations = json.load(f)

with open("backend/data/verse.json", "r", encoding="utf-8") as f:
    verses = json.load(f)


# ============================================================
# BUILD verse_id -> metadata LOOKUP
# ============================================================

verse_lookup = {
    v["id"]: v
    for v in verses
}


# ============================================================
# FILTER ENGLISH TRANSLATIONS
# ============================================================

english_translations = [
    t for t in translations
    if t["lang"] == "english"
]

print(f"English translation records: {len(english_translations)}")


# ============================================================
# GROUP TRANSLATIONS BY UNIQUE VERSE
# ============================================================

grouped = {}

for item in english_translations:

    verse_id = item["verse_id"]

    verse_data = verse_lookup.get(verse_id)

    if verse_data is None:
        continue

    chapter = verse_data["chapter_number"]
    verse = verse_data["verse_number"]

    key = (chapter, verse)

    if key not in grouped:
        grouped[key] = []

    grouped[key].append(item["description"])


print(f"Unique verses found: {len(grouped)}")


# ============================================================
# CREATE CANONICAL DOCUMENTS
# ============================================================

documents = []
metadatas = []
ids = []

for (chapter, verse), translations_for_verse in sorted(grouped.items()):

    # Combine all English translations for this verse.
    #
    # We label each one so the embedding model sees them
    # as multiple formulations of the same verse.
    combined_text = "\n".join(
        f"Translation {i + 1}: {text}"
        for i, text in enumerate(translations_for_verse)
    )

    documents.append(combined_text)

    metadatas.append({
        "chapter": chapter,
        "verse": verse,
        "translation_count": len(translations_for_verse),
    })

    ids.append(f"{chapter}_{verse}")


# ============================================================
# ADD TO CHROMA
# ============================================================

print("Adding canonical verses to Chroma...")

collection.add(
    documents=documents,
    metadatas=metadatas,
    ids=ids
)


# ============================================================
# VERIFICATION
# ============================================================

print()
print("=" * 60)
print("CHROMA REBUILD COMPLETE")
print("=" * 60)
print(f"Collection       : {COLLECTION_NAME}")
print(f"Documents        : {collection.count()}")
print(f"Original records : {len(english_translations)}")
print(f"Unique verses    : {len(documents)}")
print("=" * 60)