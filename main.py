import json

from openai import APIError
from llm_client import call_llm
from prompts import (
    build_prompt,
    build_final_prompt,
    SYSTEM_PROMPT,
    GENERATION_SYSTEM_PROMPT
)
from schemas import (
    TextAnalysis,
    LLMResponse,
    validate_response,
    validate_data,
    ResponseValidationError
)
from router import get_routing_prompt


def process_text(
    text: str,
    variant: str = "few_shot",
    show_route: bool = False
) -> dict:

    # Этап 1. Анализ текста
    analysis_prompt = build_prompt(text, variant)

    raw_analysis = call_llm(
        analysis_prompt,
        json_mode=True,
        system_prompt=SYSTEM_PROMPT
    )

    analysis = validate_response(
        raw_analysis,
        schema=TextAnalysis
    ).model_dump()

    # Этап 2. Маршрутизация
    routing_prompt = get_routing_prompt(analysis["category"])

    if show_route:
        print(f"\nВыбран маршрут: {analysis['category']}")
        print(f"Инструкция: {routing_prompt.strip()}")

    # Этап 3. Генерация ответа
    final_prompt = build_final_prompt(text, analysis)

    final_answer = call_llm(
        final_prompt,
        system_prompt=GENERATION_SYSTEM_PROMPT + "\n" + routing_prompt
    )

    # Этап 4. Сборка и валидация результата
    result = {
        **analysis,
        "final_answer": final_answer
    }

    return validate_data(result, schema=LLMResponse).model_dump()


def main():
    text = input("Введите текст: ")

    try:
        result = process_text(text, show_route=True)
        print(json.dumps(result, ensure_ascii=False, indent=4))

    except ResponseValidationError as error:
        print(f"Ошибка обработки ответа: {error}")

    except APIError as error:
        print(f"Ошибка обращения к LLM API: {type(error).__name__}")


if __name__ == "__main__":
    main()