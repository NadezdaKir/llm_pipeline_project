import json
import time
import logging

from openai import APIError
from pipeline import run_pipeline
from schemas import ResponseValidationError
from experiments.demo import ROUTING_TESTS


TEST_CASES = [
    ROUTING_TESTS[i] for i in (0, 2, 3, 5, 7, 8)
]


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s"
    )

    logging.getLogger("httpx").setLevel(logging.WARNING)

    results = []
    completed_count = 0
    category_matches = 0
    revision_count = 0

    for i, (text, expected_category, expected_intent) in enumerate(
        TEST_CASES, start=1
    ):
        print(f"\n--- Тест {i} ---")
        print(f"Исходный текст: {text}")

        record = {
            "test": i,
            "input": text,
            "expected_category": expected_category,
            "expected_intent": expected_intent
        }

        try:
            result = run_pipeline(text)
            completed_count += 1

            category_ok = result["category"] == expected_category
            category_matches += int(category_ok)
            revision_count += int(result["needs_revision"])

            record["response"] = result
            record["category_match"] = category_ok

            print(f"Категория совпала: {category_ok}")
            print(f"Ответ: {result['final_answer']}")
            print(f"Требуется доработка: {result['needs_revision']}")

        except ResponseValidationError as error:
            record["error"] = str(error)
            print(f"Ошибка валидации: {error}")

        except APIError as error:
            record["error"] = type(error).__name__
            print(f"Ошибка API: {type(error).__name__}")

        results.append(record)

        if i < len(TEST_CASES):
            time.sleep(35)

    total = len(TEST_CASES)

    print("\n--- Итоги ---")
    print(f"Полный цикл пройден: {completed_count}/{total}")
    print(f"Совпадение категорий: {category_matches}/{total}")
    print(f"Ответов с замечаниями: {revision_count}")
    print(f"Ответов без замечаний: {completed_count - revision_count}")

    with open("results/chain_results_day05.json", "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=4)

    print("Результаты сохранены в results/chain_results_day05.json")