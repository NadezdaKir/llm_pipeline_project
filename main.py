import argparse
import json
import logging
import sys


def process_text(
    text: str,
    variant: str = "few_shot",
    show_route: bool = False
) -> dict:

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
        validate_data
    )

    from router import get_routing_prompt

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

    routing_prompt = get_routing_prompt(
        analysis["category"]
    )

    if show_route:
        print(f"\nВыбран маршрут: {analysis['category']}")
        print(f"Инструкция: {routing_prompt.strip()}")

    # Этап 3. Генерация ответа

    final_prompt = build_final_prompt(text, analysis)

    final_answer = call_llm(
        final_prompt,
        system_prompt=(
            GENERATION_SYSTEM_PROMPT + "\n" + routing_prompt
        )
    )

    # Этап 4. Сборка и валидация результата

    result = {
        **analysis,
        "final_answer": final_answer
    }

    return validate_data(
        result,
        schema=LLMResponse
    ).model_dump()


def build_parser():

    parser = argparse.ArgumentParser(
        description=(
            "LLM Pipeline — интеллектуальная обработка текста"
        )
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--text",
        type=str,
        help="Текст для обработки"
    )

    mode.add_argument(
        "--demo",
        action="store_true",
        help="Запустить демонстрационные сценарии"
    )

    return parser


def main() -> int:

    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s"
    )

    logging.getLogger("httpx").setLevel(logging.WARNING)

    # Проверка конфигурации

    try:

        from pipeline import run_pipeline

    except KeyError as error:

        print(
            f"Ошибка конфигурации: отсутствует {error}. "
            "Проверьте файл .env.",
            file=sys.stderr
        )

        return 1

    from openai import APIError
    from schemas import ResponseValidationError

    # Запуск выбранного режима

    try:

        if args.demo:

            from examples.run_demo import main as run_demo

            run_demo()

            return 0

        if args.text is not None:

            text = args.text

        else:

            text = input("Введите текст: ")

        result = run_pipeline(text)

        print("\n--- Итоговый результат ---")

        print(json.dumps(
            result,
            ensure_ascii=False,
            indent=4
        ))

        if result.get("status") == "degraded":

            print("\nПайплайн перешёл в резервный режим.")

            return 1

        if result["needs_revision"]:

            print("\nВнимание: ответ требует доработки.")

        return 0

    except ResponseValidationError as error:

        print(
            f"Ошибка валидации: {error}",
            file=sys.stderr
        )

        return 1

    except APIError as error:

        print(
            f"Ошибка API: {type(error).__name__}",
            file=sys.stderr
        )

        return 1

    except (KeyboardInterrupt, EOFError):

        print("\nРабота программы завершена.")

        return 1


if __name__ == "__main__":
    sys.exit(main())