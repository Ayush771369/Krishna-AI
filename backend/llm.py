import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from prompts import SYSTEM_PROMPT

# Load .env from the project root (parent of backend/)
load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
)


def generate_response(query, context, metadatas=None):

    # Label each verse with its chapter and verse so the model can cite
    # precisely (e.g. "Bhagavad Gita 2.47") rather than guessing.
    if metadatas:
        verse_lines = context.split("\n")
        labeled = []
        for line, meta in zip(verse_lines, metadatas):
            chapter = meta.get("chapter", "?") if meta else "?"
            verse_num = meta.get("verse", "?") if meta else "?"
            labeled.append(f"Bhagavad Gita {chapter}.{verse_num}: {line}")
        context = "\n".join(labeled)

    prompt = f"""
    {SYSTEM_PROMPT}

    Use the following Bhagavad Gita verses as grounding context:

    {context}

    User Question:
    {query}
    """

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content
