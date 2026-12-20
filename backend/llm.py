import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from prompts import SYSTEM_PROMPT

# Load .env from the project root (parent of backend/)
load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # Ollama doesn't require a real key, but OpenAI client needs one
)


def generate_response(query, context):

    prompt = f"""
    {SYSTEM_PROMPT}

    Use the following Bhagavad Gita verses as grounding context:

    {context}

    User Question:
    {query}
    """

    response = client.chat.completions.create(
        model="qwen3:4b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content
