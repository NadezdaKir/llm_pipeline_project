import logging
from typing import Callable, Any

from llm_client import call_llm
from prompts import build_fallback_prompt
from schemas import ResponseValidationError

logger = logging.getLogger(__name__)


def call_with_fallback(
    prompt: str,
    validator: Callable[[str], Any],
    system_prompt: str = "",
    json_mode: bool = False,
    stage_name: str = "LLM"
) -> Any:

    response = call_llm(
        prompt,
        json_mode=json_mode,
        system_prompt=system_prompt
    )

    try:
        return validator(response)

    except ResponseValidationError as error:

        logger.warning(
            "%s: ошибка валидации — %s",
            stage_name,
            error
        )

        logger.info(
            "%s: запускаем fallback",
            stage_name
        )

        fallback_prompt = build_fallback_prompt(
            original_prompt=prompt,
            error_message=str(error),
            json_mode=json_mode
        )

        response = call_llm(
            fallback_prompt,
            json_mode=json_mode,
            system_prompt=system_prompt
        )

        result = validator(response)

        logger.info(
            "%s: fallback выполнен успешно",
            stage_name
        )

        return result