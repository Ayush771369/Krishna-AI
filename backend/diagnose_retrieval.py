import chromadb

# Connect to the same Chroma DB used by the project
client = chromadb.PersistentClient(path="./db")
collection = client.get_collection(name="gita")


TEST_CASES = [
    {
        "id": "q07",
        "query": "What does Krishna teach about performing one's duty without being attached to the results?",
        "gold": (2, 47),
    },
    {
        "id": "q08",
        "query": "What does Krishna say about remaining balanced in success and failure?",
        "gold": (2, 48),
    },
    {
        "id": "q18",
        "query": "When does Krishna say that He manifests Himself in the world?",
        "gold": (4, 7),
    },
    {
        "id": "q26",
        "query": "What does Krishna say about controlling the restless and turbulent mind?",
        "gold": (6, 35),
    },
    {
        "id": "q29",
        "query": "What does Krishna say about meditation and the mind?",
        "gold": (10, 20),
    },
    {
        "id": "q40",
        "query": "What does Krishna say about surrendering to Him and taking refuge in Him?",
        "gold": (18, 66),
    },
    {
        "id": "q41",
        "query": "What does Sanjaya say about the presence of Krishna and Arjuna and the resulting victory and righteousness?",
        "gold": (18, 78),
    },
]


def print_result(rank, metadata, document, distance, gold):
    chapter = metadata.get("chapter")
    verse = metadata.get("verse")

    is_gold = (chapter, verse) == gold

    print(f"\n  Rank #{rank}")
    print(f"  Verse     : {chapter}.{verse}")
    print(f"  Distance  : {distance:.6f}")
    print(f"  Gold?     : {'YES' if is_gold else 'NO'}")
    print(f"  Text      : {document[:500]}")


print("=" * 90)
print("KRISHNA AI RETRIEVAL DIAGNOSTIC")
print("=" * 90)

print(f"\nCollection size: {collection.count()}")

for case in TEST_CASES:

    print("\n" + "=" * 90)
    print(f"{case['id']}")
    print(f"QUERY : {case['query']}")
    print(f"GOLD  : {case['gold'][0]}.{case['gold'][1]}")
    print("=" * 90)

    results = collection.query(
        query_texts=[case["query"]],
        n_results=10,
        include=["documents", "metadatas", "distances"],
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    seen_verses = set()

    for i, (doc, metadata, distance) in enumerate(
        zip(documents, metadatas, distances),
        start=1
    ):
        verse_key = (
            metadata.get("chapter"),
            metadata.get("verse"),
        )

        duplicate = verse_key in seen_verses
        seen_verses.add(verse_key)

        print_result(
            i,
            metadata,
            doc,
            distance,
            case["gold"],
        )

        if duplicate:
            print("  DUPLICATE VERSE: same chapter.verse appeared earlier")

    print("\nUnique verses retrieved:")

    unique = []
    seen = set()

    for metadata in metadatas:
        verse_key = (
            metadata.get("chapter"),
            metadata.get("verse"),
        )

        if verse_key not in seen:
            unique.append(verse_key)
            seen.add(verse_key)

    print("  " + ", ".join(f"{c}.{v}" for c, v in unique))


print("\n" + "=" * 90)
print("DIAGNOSTIC COMPLETE")
print("=" * 90)