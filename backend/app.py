import os # type: ignore
from fastapi import FastAPI # type: ignore
from pydantic import BaseModel # type: ignore

from rag import USE_RERANKER, retrieve_verses, retrieve_verses_hybrid_reranked, warm_up
from llm import generate_response


# Phrases the model uses (per the updated SYSTEM_PROMPT) to signal that a
# question is out of Krishna AI's scope and it is declining to answer.
_DECLINE_PHRASES = [
    "outside krishna ai's scope",
    "outside my scope",
    "falls outside my scope",
    "falls outside my purpose",
    "outside my purpose",
    "falls outside krishna ai's scope",
]


def _looks_like_decline(response: str) -> bool:

    lowered = response.lower()
    return any(phrase in lowered for phrase in _DECLINE_PHRASES)


app = FastAPI()


@app.on_event("startup")
def _startup():
    """Optionally warm up the embedding model so the first request isn't slow.

    Disabled by default to avoid OOM on memory-constrained deploy targets
    (e.g. Render free tier at 512Mi). Enable with KRISHNA_WARM_UP=true.
    """
    if os.environ.get("KRISHNA_WARM_UP", "").lower() == "true":
        warm_up()

@app.get("/")
def home():
    return {"message": "Krishna AI Backend Running"}

from fastapi.middleware.cors import CORSMiddleware # type: ignore

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)




class ChatRequest(BaseModel):
    message: str


@app.post("/chat")
async def chat(request: ChatRequest):

    query = request.message

    if USE_RERANKER:

        context, metadata = retrieve_verses_hybrid_reranked(query)

    else:

        context, metadata = retrieve_verses(query)

    response = generate_response(query, context, metadata)

    references = []

    # If the model declined the question (out of scope), do not attach
    # retrieved-verse citations even though retrieval ran unconditionally.
    if not _looks_like_decline(response):
        for item in metadata:
            references.append(
                f"Bhagavad Gita {item['chapter']}.{item['verse']}"
            )

    return {
        "response": response,
        "references": references
    }


















