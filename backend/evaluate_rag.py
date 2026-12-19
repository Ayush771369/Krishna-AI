import json
import re
import time
import chromadb

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from llm import generate_response


# ============================================================
# CONFIG
# ============================================================

CHROMA_PATH = "./db"
COLLECTION_NAME = "gita"

DENSE_K = 50
BM25_K = 50
RRF_K = 60
RERANK_K = 50

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L2-v2"

OUTPUT_FILE = "rag_evaluation_results.json"


# ============================================================
# 41-QUERY BENCHMARK
# ============================================================

QUESTIONS = [
    {
        "id": "q01",
        "question": "What does Krishna say about the nature of the soul?"
    },
    {
        "id": "q02",
        "question": "What does Krishna teach about the imperishable nature of the soul?"
    },
    {
        "id": "q03",
        "question": "What does Krishna say about performing one's duty?"
    },
    {
        "id": "q04",
        "question": "What does Krishna say about controlling the senses?"
    },
    {
        "id": "q05",
        "question": "What is the importance of performing action without attachment?"
    },
    {
        "id": "q06",
        "question": "What does Krishna say about desire and anger?"
    },
    {
        "id": "q07",
        "question": "What does Krishna teach about performing one's duty without being attached to the results?"
    },
    {
        "id": "q08",
        "question": "What does Krishna say about the person who is free from desire?"
    },
    {
        "id": "q09",
        "question": "What does Krishna say about sacrifice?"
    },
    {
        "id": "q10",
        "question": "What does Krishna say about knowledge and wisdom?"
    },
    {
        "id": "q11",
        "question": "What does Krishna say about controlling the mind?"
    },
    {
        "id": "q12",
        "question": "How does Krishna describe the person who remains peaceful despite desires entering the mind?"
    },
    {
        "id": "q13",
        "question": "What does Krishna say about meditation?"
    },
    {
        "id": "q14",
        "question": "What happens to a person who fails to control their mind?"
    },
    {
        "id": "q15",
        "question": "What does Krishna say about acting according to one's nature?"
    },
    {
        "id": "q16",
        "question": "Why does Krishna say that great people should act as examples for others?"
    },
    {
        "id": "q17",
        "question": "What does Krishna say about doing one's duty according to one's nature?"
    },
    {
        "id": "q18",
        "question": "What does Krishna say about the origin of action?"
    },
    {
        "id": "q19",
        "question": "For what purpose does Krishna say that He appears age after age?"
    },
    {
        "id": "q20",
        "question": "What does Krishna say about knowledge being superior to action?"
    },
    {
        "id": "q21",
        "question": "What does Krishna say about surrendering actions to Him?"
    },
    {
        "id": "q22",
        "question": "What does Krishna say about renunciation?"
    },
    {
        "id": "q23",
        "question": "What does Krishna advise a person to do when the mind needs to be lifted or controlled?"
    },
    {
        "id": "q24",
        "question": "What does Krishna say about seeing the same spiritual reality in all beings?"
    },
    {
        "id": "q25",
        "question": "What does Krishna say about devotion?"
    },
    {
        "id": "q26",
        "question": "What does Krishna say about the person who is devoted to Him?"
    },
    {
        "id": "q27",
        "question": "What does Krishna promise to devotees who constantly think of Him and worship Him with devotion?"
    },
    {
        "id": "q28",
        "question": "What does Krishna say about different forms of worship?"
    },
    {
        "id": "q29",
        "question": "What does Krishna say about surrendering everything to Him?"
    },
    {
        "id": "q30",
        "question": "What does Krishna say about the qualities of a wise person?"
    },
    {
        "id": "q31",
        "question": "How does Krishna describe the qualities of a devotee who is dear to Him?"
    },
    {
        "id": "q32",
        "question": "What kind of person does Krishna say is not agitated by others and does not agitate others?"
    },
    {
        "id": "q33",
        "question": "What does Krishna say about the three modes of material nature?"
    },
    {
        "id": "q34",
        "question": "What does Krishna say about sattva, rajas and tamas?"
    },
    {
        "id": "q35",
        "question": "What does Krishna say about the qualities of a person with divine nature?"
    },
    {
        "id": "q36",
        "question": "What does Krishna say about faith?"
    },
    {
        "id": "q37",
        "question": "What does Krishna say about the different types of faith?"
    },
    {
        "id": "q38",
        "question": "What does Krishna say about the three types of happiness?"
    },
    {
        "id": "q39",
        "question": "What does Krishna say about one's prescribed duty?"
    },
    {
        "id": "q40",
        "question": "What does Krishna say about taking refuge in Him?"
    },
    {
        "id": "q41",
        "question": "What does Krishna say about surrender and attaining Him?"
    },
]


# ============================================================
# LOAD CHROMA
# ============================================================

print("=" * 72)
print("KRISHNA AI — END-TO-END RAG EVALUATION")
print("=" * 72)

print("\nConnecting to Chroma...")

client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_collection(name=COLLECTION_NAME)

data = collection.get(
    include=["documents", "metadatas"]
)

documents = data["documents"]
metadatas = data["metadatas"]

print(f"Collection size : {len(documents)}")


# ============================================================
# BM25
# ============================================================

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


print("\nBuilding BM25...")

tokenized_docs = [tokenize(doc) for doc in documents]
bm25 = BM25Okapi(tokenized_docs)

print("BM25 ready.")


# ============================================================
# RERANKER
# ============================================================

print("\nLoading CrossEncoder...")

reranker = CrossEncoder(RERANKER_MODEL)

print(f"Reranker : {RERANKER_MODEL}")


# ============================================================
# DENSE RETRIEVAL
# ============================================================

def dense_retrieve(query, k=DENSE_K):

    result = collection.query(
        query_texts=[query],
        n_results=k
    )

    ids = result["ids"][0]

    # Convert IDs to document indexes
    id_to_index = {
        str(data_id): i
        for i, data_id in enumerate(data["ids"])
    }

    indexes = [
        id_to_index[str(doc_id)]
        for doc_id in ids
    ]

    return indexes


# ============================================================
# BM25 RETRIEVAL
# ============================================================

def bm25_retrieve(query, k=BM25_K):

    scores = bm25.get_scores(tokenize(query))

    ranked = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    return ranked[:k]


# ============================================================
# RRF
# ============================================================

def reciprocal_rank_fusion(rankings, rrf_k=RRF_K):

    scores = {}

    for ranking in rankings:

        for rank, doc_index in enumerate(ranking, start=1):

            scores[doc_index] = scores.get(doc_index, 0.0)

            scores[doc_index] += 1.0 / (rrf_k + rank)

    ranked = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return [doc_index for doc_index, _ in ranked]


# ============================================================
# HYBRID + RERANK
# ============================================================

def retrieve_final(query):

    dense = dense_retrieve(query, DENSE_K)

    bm25_results = bm25_retrieve(query, BM25_K)

    hybrid = reciprocal_rank_fusion(
        [dense, bm25_results]
    )

    candidates = hybrid[:RERANK_K]

    pairs = [
        [query, documents[i]]
        for i in candidates
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: x[1],
        reverse=True
    )

    final_indexes = [
        doc_index
        for doc_index, _ in ranked
    ]

    return final_indexes


# ============================================================
# GENERATE ANSWER
# ============================================================

def build_context(indexes, top_k=5):

    selected = indexes[:top_k]

    context_parts = []

    for idx in selected:

        meta = metadatas[idx]
        doc = documents[idx]

        chapter = meta.get("chapter", "?")
        verse = meta.get("verse", "?")

        context_parts.append(
            f"[Bhagavad Gita {chapter}.{verse}]\n{doc}"
        )

    return "\n\n".join(context_parts)


# ============================================================
# RUN GENERATION
# ============================================================

results = []

print("\nRunning end-to-end evaluation...\n")

for number, item in enumerate(QUESTIONS, start=1):

    qid = item["id"]
    question = item["question"]

    print(f"[{number:02d}/{len(QUESTIONS)}] {qid}: {question}")

    start = time.perf_counter()

    try:

        final_indexes = retrieve_final(question)

        context = build_context(
            final_indexes,
            top_k=5
        )

        answer = generate_response(
            question,
            context
        )

        latency = (
            time.perf_counter() - start
        ) * 1000

        retrieved = []

        for idx in final_indexes[:10]:

            meta = metadatas[idx]

            retrieved.append({
                "chapter": meta.get("chapter"),
                "verse": meta.get("verse"),
                "text": documents[idx]
            })

        results.append({
            "id": qid,
            "question": question,
            "context": context,
            "retrieved_top10": retrieved,
            "answer": answer,
            "latency_ms": round(latency, 2)
        })

        print(
            f"    latency: {latency:.2f} ms"
        )

    except Exception as e:

        print(f"    ERROR: {e}")

        results.append({
            "id": qid,
            "question": question,
            "error": str(e)
        })


# ============================================================
# SAVE RESULTS
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=2,
        ensure_ascii=False
    )


# ============================================================
# SUMMARY
# ============================================================

successful = [
    r for r in results
    if "answer" in r
]

latencies = [
    r["latency_ms"]
    for r in successful
]

print("\n" + "=" * 72)
print("GENERATION SUMMARY")
print("=" * 72)

print(
    f"Questions evaluated : {len(successful)}/{len(QUESTIONS)}"
)

if latencies:

    print(
        f"Average latency     : {sum(latencies) / len(latencies):.2f} ms"
    )

    sorted_latencies = sorted(latencies)

    p50 = sorted_latencies[
        len(sorted_latencies) // 2
    ]

    p95_index = int(
        0.95 * (len(sorted_latencies) - 1)
    )

    p95 = sorted_latencies[p95_index]

    print(f"P50 latency         : {p50:.2f} ms")
    print(f"P95 latency         : {p95:.2f} ms")


print(f"\nSaved results to    : {OUTPUT_FILE}")

print("\n" + "=" * 72)
print("END")
print("=" * 72)