import json

from experiments.demo import TEST_TEXTS
from main import process_text


VARIANTS = ["basic", "constrained", "few_shot"]


def evaluate_result(result: dict) -> dict:
    summary = result["summary"]
    key_points = result["key_points"]
    helpful_response = result["final_answer"]

    if not (
        isinstance(summary, str)
        and isinstance(key_points, list)
        and all(isinstance(point, str) for point in key_points)
        and isinstance(helpful_response, str)
    ):
        raise ValueError("Некорректные типы полей")

    summary_words = len(summary.split())
    key_points_count = len(key_points)
    response_words = len(helpful_response.split())

    return {
        "summary_words": summary_words,
        "key_points_count": key_points_count,
        "response_words": response_words,
        "passed": (
            1 <= summary_words <= 30
            and key_points_count == 3
            and all(point.strip() for point in key_points)
            and 1 <= response_words <= 60
        )
    }


def main():
    results = []

    for variant in VARIANTS:
        print(f"\n--- {variant} ---")

        for i, text in enumerate(TEST_TEXTS, start=1):
            record = {
                "variant": variant,
                "test": i,
                "input": text
            }

            try:
                result = process_text(text, variant)
                record["response"] = result
                metrics = evaluate_result(result)
                record["metrics"] = metrics

                print(f"Тест {i}: {metrics}")

            except Exception as error:
                record["error"] = type(error).__name__
                print(f"Тест {i}: {type(error).__name__}")

            results.append(record)

    with open("results/prompt_comparison_day04.json", "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=4)

    print("\nРезультаты сохранены в results/prompt_comparison_day04.json")


if __name__ == "__main__":
    main()