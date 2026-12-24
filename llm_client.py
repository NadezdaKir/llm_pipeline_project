import os
import time
import logging

from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError, APIStatusError


load_dotenv()

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
INITIAL_DELAY = 2

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url=os.environ["LLM_BASE_URL"],
    max_retries=0,
    timeout=60.0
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

    for attempt in range(1, MAX_ATTEMPTS + 1):

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                **options
            )

            if not response.choices:
                return ""

            return response.choices[0].message.content or ""

        except (APIConnectionError, APIStatusError) as error:

            retryable = isinstance(error, APIConnectionError)

            if isinstance(error, APIStatusError):
                retryable = (
                    error.status_code in (408, 429)
                    or 500 <= error.status_code < 600
                )

            if not retryable or attempt == MAX_ATTEMPTS:
                logger.error(
                    "Запрос завершился ошибкой: %s",
                    type(error).__name__
                )
                raise

            delay = INITIAL_DELAY * (2 ** (attempt - 1))

            logger.warning(
                "Ошибка API: %s. Попытка %s/%s. "
                "Повтор через %s сек.",
                type(error).__name__,
                attempt,
                MAX_ATTEMPTS,
                delay
            )

            time.sleep(delay)