import json
import logging

from pathlib import Path
from pipeline import run_pipeline


logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)

logging.getLogger("httpx").setLevel(logging.WARNING)


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "examples" / "demo_inputs.json"

OUTPUT_FILE = BASE_DIR / "results" / "demo_day07_results.json"


def main():

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        test_cases = json.load(file)

    results = []

    completed = 0
    degraded = 0
    correct_categories = 0
    needs_revision = 0

    for case in test_cases:

        print(f"\n--- Сценарий {case['id']} ---")
        print("Исходный текст:", case["text"])

        result = run_pipeline(case["text"])

        category_match = (
            result.get("category") == case["expected_category"]
        )

        if category_match:
            correct_categories += 1

        if result.get("status") == "degraded":

            degraded += 1

        else:

            completed += 1

            if result["needs_revision"]:
                needs_revision += 1

        print("Ожидаемая категория:", case["expected_category"])
        print("Полученная категория:", result.get("category"))
        print("Категория совпала:", category_match)

        print("\nИтоговый результат:")

        print(json.dumps(
            result,
            ensure_ascii=False,
            indent=4
        ))

        results.append({
            "id": case["id"],
            "input": case["text"],
            "expected_category": case["expected_category"],
            "category_match": category_match,
            "result": result
        })

    print("\n--- Итоги демонстрации ---")

    print(f"Всего сценариев: {len(test_cases)}")
    print(f"Полный цикл пройден: {completed}/{len(test_cases)}")
    print(f"Резервный режим: {degraded}")

    print(
        f"Совпадение категорий: "
        f"{correct_categories}/{len(test_cases)}"
    )

    print(f"Ответов с замечаниями: {needs_revision}")
    print(f"Ответов без замечаний: {completed - needs_revision}")

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"\nРезультаты сохранены в {OUTPUT_FILE}")


if __name__ == "__main__":
    main()