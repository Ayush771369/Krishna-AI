import json
import os
import re
import statistics
import time
import random

from openai import OpenAI #type: ignore
from dotenv import load_dotenv #type: ignore


# ============================================================
# CONFIG
# ============================================================

RESULTS_FILE = "rag_evaluation_results.json"
QUESTIONS_FILE = "eval_questions.json"
OUTPUT_FILE = "generation_evaluation_results.json"

JUDGE_MODEL = "openai/gpt-oss-20b"

MAX_RETRIES = 6
BASE_RETRY_SECONDS = 2


# ============================================================
# CLIENT
# ============================================================

load_dotenv()

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY")
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 72)
print("KRISHNA AI — GENERATION EVALUATION")
print("=" * 72)

with open(
    RESULTS_FILE,
    "r",
    encoding="utf-8"
) as f:
    results = json.load(f)

with open(
    QUESTIONS_FILE,
    "r",
    encoding="utf-8"
) as f:
    questions = json.load(f)

print(f"\nGenerated answers : {len(results)}")
print(f"Gold questions   : {len(questions)}")


# ============================================================
# HELPERS
# ============================================================

def normalize_verse(value):
    """
    Normalize a verse representation into:

        (chapter, verse)

    Supported formats:
        [13, 21]
        (13, 21)
        {"chapter": 13, "verse": 21}
    """

    if isinstance(value, (list, tuple)):
        return int(value[0]), int(value[1])

    if isinstance(value, dict):
        return (
            int(value["chapter"]),
            int(value["verse"])
        )

    raise ValueError(
        f"Unsupported verse format: {value}"
    )


def get_gold_verse(question):
    """
    Use the first gold verse exactly as the benchmark does.
    """

    gold = question["gold"]

    if isinstance(gold, list) and len(gold) > 0:
        return normalize_verse(gold[0])

    return normalize_verse(gold)


def extract_citations(answer):
    """
    Extract citations such as:

        [13.21]
        【13.21】
        (13.21)
        BG 13.21
        Bhagavad Gita 13.21
        Gita 13.21

    Returns unique (chapter, verse) tuples.
    """

    patterns = [
        r'【\s*(\d+)\s*\.\s*(\d+)\s*】',
        r'\[\s*(\d+)\s*\.\s*(\d+)\s*\]',
        r'\(\s*(\d+)\s*\.\s*(\d+)\s*\)',
        r'(?:BG|Bhagavad\s+Gita|Gita)\s+(\d+)\s*\.\s*(\d+)',
    ]

    citations = []

    for pattern in patterns:

        matches = re.findall(
            pattern,
            answer,
            flags=re.IGNORECASE
        )

        for chapter, verse in matches:

            citation = (
                int(chapter),
                int(verse)
            )

            if citation not in citations:
                citations.append(citation)

    return citations


def verse_set_from_items(items):
    """
    Convert retrieved verse objects into a set of:

        (chapter, verse)
    """

    return {
        (
            int(item["chapter"]),
            int(item["verse"])
        )
        for item in items
    }


# ============================================================
# JUDGE PROMPT
# ============================================================

JUDGE_SYSTEM_PROMPT = """
You are a strict evaluator for a Retrieval-Augmented Generation
system answering questions about the Bhagavad Gita.

You must evaluate ONLY using the supplied question, retrieved context,
and generated answer.

Do not reward an answer merely because it is generally true according
to your own knowledge.

Evaluate two dimensions:

1. FAITHFULNESS

Does the generated answer make claims that are supported by the
retrieved context?

Score:

5 = Nearly every substantive claim is directly supported.
4 = Mostly supported, with only minor unsupported elaboration.
3 = Mixed; several claims are supported but some are unsupported.
2 = Significant unsupported claims.
1 = Mostly unsupported or contradicts the retrieved context.

2. ANSWER RELEVANCE

Does the answer directly answer the user's question?

Score:

5 = Direct, complete and focused.
4 = Good answer with minor irrelevant material.
3 = Partially answers the question.
2 = Mostly indirect or incomplete.
1 = Does not meaningfully answer the question.

Be strict.

Do not infer support from general knowledge.

Return ONLY valid JSON in exactly this structure:

{
  "faithfulness": <integer 1-5>,
  "answer_relevance": <integer 1-5>,
  "faithfulness_reason": "<short reason>",
  "relevance_reason": "<short reason>"
}
"""


# ============================================================
# LLM JUDGE WITH RETRY / BACKOFF
# ============================================================

def judge_answer(
    question,
    context,
    answer,
    max_retries=MAX_RETRIES
):

    prompt = f"""
QUESTION:

{question}

RETRIEVED CONTEXT:

{context}

GENERATED ANSWER:

{answer}
"""

    for attempt in range(max_retries):

        try:

            response = client.chat.completions.create(
                model=JUDGE_MODEL,
                temperature=0,
                messages=[
                    {
                        "role": "system",
                        "content": JUDGE_SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            text = response.choices[0].message.content.strip()

            # Remove accidental markdown fences.
            text = re.sub(
                r"^```json\s*",
                "",
                text,
                flags=re.IGNORECASE
            )

            text = re.sub(
                r"\s*```$",
                "",
                text
            )

            return json.loads(text)

        except Exception as e:

            error_text = str(e)

            # Retry only rate-limit errors.
            if "429" not in error_text:
                raise

            wait_time = min(
                BASE_RETRY_SECONDS * (2 ** attempt)
                + random.uniform(0, 1),
                30
            )

            print(
                f"    Rate limited. "
                f"Retry {attempt + 1}/{max_retries} "
                f"in {wait_time:.1f}s..."
            )

            time.sleep(wait_time)

    raise RuntimeError(
        "Judge failed after maximum retries."
    )


# ============================================================
# BUILD QUESTION → GOLD MAP
# ============================================================

gold_by_id = {}

for question in questions:

    qid = question.get("id")

    gold_by_id[qid] = get_gold_verse(question)


# ============================================================
# EVALUATION
# ============================================================

evaluated = []

print("\nRunning generation evaluation...\n")

for index, item in enumerate(results, start=1):

    qid = item["id"]

    question = item["question"]
    answer = item["answer"]
    context = item["context"]

    gold = gold_by_id.get(qid)

    print(
        f"[{index:02d}/{len(results)}] {qid}"
    )

    # --------------------------------------------------------
    # Citation extraction
    # --------------------------------------------------------

    citations = extract_citations(answer)

    # --------------------------------------------------------
    # Retrieved verse sets
    # --------------------------------------------------------

    retrieved_items = item.get(
        "retrieved_top10",
        []
    )

    retrieved_top3 = verse_set_from_items(
        retrieved_items[:3]
    )

    retrieved_top5 = verse_set_from_items(
        retrieved_items[:5]
    )

    retrieved_top10 = verse_set_from_items(
        retrieved_items[:10]
    )

    # --------------------------------------------------------
    # Citation grounding
    # --------------------------------------------------------

    grounded_citations = [
        citation
        for citation in citations
        if citation in retrieved_top10
    ]

    if citations:

        citation_grounding = (
            len(grounded_citations)
            / len(citations)
        )

    else:

        citation_grounding = None

    # --------------------------------------------------------
    # Gold verse retrieval
    # --------------------------------------------------------

    gold_retrieved_top3 = (
        gold in retrieved_top3
        if gold is not None
        else False
    )

    gold_retrieved_top5 = (
        gold in retrieved_top5
        if gold is not None
        else False
    )

    gold_retrieved_top10 = (
        gold in retrieved_top10
        if gold is not None
        else False
    )

    # --------------------------------------------------------
    # LLM judge
    # --------------------------------------------------------

    try:

        judgment = judge_answer(
            question,
            context,
            answer
        )

        faithfulness = int(
            judgment["faithfulness"]
        )

        relevance = int(
            judgment["answer_relevance"]
        )

    except Exception as e:

        print(
            f"    Judge ERROR: {e}"
        )

        faithfulness = None
        relevance = None

        judgment = {
            "faithfulness_reason": "",
            "relevance_reason": ""
        }

    # --------------------------------------------------------
    # Save result
    # --------------------------------------------------------

    evaluated.append({

        "id": qid,

        "question": question,

        "gold_verse": (
            list(gold)
            if gold
            else None
        ),

        "answer": answer,

        "citations": [
            list(citation)
            for citation in citations
        ],

        "grounded_citations": [
            list(citation)
            for citation in grounded_citations
        ],

        "citation_grounding": (
            round(
                citation_grounding,
                4
            )
            if citation_grounding is not None
            else None
        ),

        "gold_verse_retrieved_top3":
            gold_retrieved_top3,

        "gold_verse_retrieved_top5":
            gold_retrieved_top5,

        "gold_verse_retrieved_top10":
            gold_retrieved_top10,

        "faithfulness":
            faithfulness,

        "answer_relevance":
            relevance,

        "faithfulness_reason":
            judgment.get(
                "faithfulness_reason",
                ""
            ),

        "relevance_reason":
            judgment.get(
                "relevance_reason",
                ""
            ),

        "latency_ms":
            item.get("latency_ms")
    })


# ============================================================
# AGGREGATE METRICS
# ============================================================

faithfulness_scores = [
    item["faithfulness"]
    for item in evaluated
    if item["faithfulness"] is not None
]

relevance_scores = [
    item["answer_relevance"]
    for item in evaluated
    if item["answer_relevance"] is not None
]

citation_scores = [
    item["citation_grounding"]
    for item in evaluated
    if item["citation_grounding"] is not None
]


# ------------------------------------------------------------
# Average generation scores
# ------------------------------------------------------------

avg_faithfulness = (
    statistics.mean(
        faithfulness_scores
    )
    if faithfulness_scores
    else 0
)

avg_relevance = (
    statistics.mean(
        relevance_scores
    )
    if relevance_scores
    else 0
)

avg_citation_grounding = (
    statistics.mean(
        citation_scores
    )
    if citation_scores
    else 0
)


# ------------------------------------------------------------
# Citation coverage
#
# Number of answers containing at least one citation.
# ------------------------------------------------------------

citation_coverage_count = sum(
    1
    for item in evaluated
    if item["citations"]
)

citation_coverage = (
    citation_coverage_count
    / len(evaluated)
    if evaluated
    else 0
)


# ------------------------------------------------------------
# Gold verse recall
# ------------------------------------------------------------

gold_top3_count = sum(
    item["gold_verse_retrieved_top3"]
    for item in evaluated
)

gold_top5_count = sum(
    item["gold_verse_retrieved_top5"]
    for item in evaluated
)

gold_top10_count = sum(
    item["gold_verse_retrieved_top10"]
    for item in evaluated
)


# ============================================================
# SAVE
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        evaluated,
        f,
        indent=2,
        ensure_ascii=False
    )


# ============================================================
# RESULTS
# ============================================================

print("\n")
print("=" * 72)
print("GENERATION EVALUATION RESULTS")
print("=" * 72)

print(
    f"\nQuestions evaluated : "
    f"{len(evaluated)}"
)

print(
    f"\nFaithfulness        : "
    f"{avg_faithfulness:.2f} / 5"
)

print(
    f"Answer Relevance    : "
    f"{avg_relevance:.2f} / 5"
)

print(
    f"Citation Grounding  : "
    f"{avg_citation_grounding * 100:.2f}%"
)

print(
    f"Citation Coverage   : "
    f"{citation_coverage * 100:.2f}%"
)

print()

print(
    f"Gold Verse Recall@3 : "
    f"{gold_top3_count}/{len(evaluated)} "
    f"({gold_top3_count / len(evaluated) * 100:.2f}%)"
)

print(
    f"Gold Verse Recall@5 : "
    f"{gold_top5_count}/{len(evaluated)} "
    f"({gold_top5_count / len(evaluated) * 100:.2f}%)"
)

print(
    f"Gold Verse Recall@10: "
    f"{gold_top10_count}/{len(evaluated)} "
    f"({gold_top10_count / len(evaluated) * 100:.2f}%)"
)


# ============================================================
# FAILURE ANALYSIS
# ============================================================

print("\n")
print("=" * 72)
print("LOW-QUALITY ANSWERS")
print("=" * 72)

low_quality = sorted(
    evaluated,
    key=lambda x: (
        x["faithfulness"] or 0,
        x["answer_relevance"] or 0
    )
)


for item in low_quality[:10]:

    print(
        f"\n{item['id']}"
        f" | Faithfulness: "
        f"{item['faithfulness']}/5"
        f" | Relevance: "
        f"{item['answer_relevance']}/5"
    )

    print(
        f"Question: "
        f"{item['question']}"
    )

    print(
        f"Answer: "
        f"{item['answer'][:500].replace(chr(10), ' ')}"
    )

    print(
        f"Reason: "
        f"{item['faithfulness_reason']}"
    )


# ============================================================
# END
# ============================================================

print("\n")
print("=" * 72)
print("END")
print("=" * 72)

print(
    f"\nDetailed results saved to: "
    f"{OUTPUT_FILE}"
)