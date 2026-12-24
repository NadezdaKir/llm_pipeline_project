import json
import logging

from pipeline import run_pipeline


logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)

logging.getLogger("httpx").setLevel(logging.WARNING)


TEST_TEXTS = [
    (
        "После обновления приложение перестало загружать "
        "файлы. Появляется ошибка 500. Как устранить проблему?"
    ),
    (
        "С меня дважды списали оплату за подписку. "
        "Я недовольна и хочу вернуть лишнюю сумму."
    ),
    (
        "Рассматриваю покупку годовой подписки. "
        "Чем отличаются тарифы и есть ли пробный период?"
    )
]


def main():

    results = []

    completed = 0
    degraded = 0
    needs_revision = 0

    for i, text in enumerate(TEST_TEXTS, start=1):

        print(f"\n--- Тест {i} ---")
        print("Исходный текст:", text)

        result = run_pipeline(text)

        if result.get("status") == "degraded":

            degraded += 1
            print("Статус: резервный режим")

        else:

            completed += 1
            print("Статус: полный цикл пройден")

            if result["needs_revision"]:
                needs_revision += 1

        print(json.dumps(
            result,
            ensure_ascii=False,
            indent=4
        ))

        results.append({
            "input": text,
            "result": result
        })

    print("\n--- Итоги ---")

    print(f"Полный цикл пройден: {completed}/{len(TEST_TEXTS)}")
    print(f"Резервный режим: {degraded}")
    print(f"Ответов с замечаниями: {needs_revision}")
    print(f"Ответов без замечаний: {completed - needs_revision}")

    with open(
        "results/resilience_results_day06.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("Результаты сохранены в results/resilience_results_day06.json")


if __name__ == "__main__":
    main()