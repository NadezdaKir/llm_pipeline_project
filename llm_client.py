import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url=os.environ["LLM_BASE_URL"]
)

MODEL = os.environ["LLM_MODEL"]


def call_llm(
    prompt: str,
    json_mode: bool = False,
    system_prompt: str = ""
) -> str:

    options = {}

    if json_mode:
        options["response_format"] = {"type": "json_object"}

    messages = []

    if system_prompt:
        messages.append({
            "role": "system",
            "content": system_prompt
        })

    messages.append({
        "role": "user",
        "content": prompt
    })

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        **options
    )

    return response.choices[0].message.content or ""