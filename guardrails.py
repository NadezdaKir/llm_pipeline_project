from typing import Optional
from pydantic import BaseModel

from schemas import validate_response, ResponseValidationError


def validate_text_response(
    response: str,
    max_words: Optional[int] = None,
    field_name: str = "Ответ"
) -> str:

    if not isinstance(response, str) or not response.strip():
        raise ResponseValidationError(
            f"{field_name}: пустой или некорректный ответ"
        )

    response = response.strip()

    word_count = len(response.split())

    if max_words is not None and word_count > max_words:
        raise ResponseValidationError(
            f"{field_name}: превышен лимит длины. "
            f"Получено {word_count} слов, максимум {max_words}"
        )

    return response


def validate_structured_response(
    raw_response: str,
    schema: type[BaseModel],
    word_limits: Optional[dict[str, int]] = None
) -> dict:

    validate_text_response(raw_response)

    result = validate_response(
        raw_response,
        schema=schema
    ).model_dump()

    for field, max_words in (word_limits or {}).items():
        result[field] = validate_text_response(
            result[field],
            max_words=max_words,
            field_name=field
        )

    return result