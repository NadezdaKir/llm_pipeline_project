import json
import time

from openai import APIError
from main import process_text
from schemas import ResponseValidationError


# Тестовые тексты для сравнения промптов
TEST_TEXTS = [
    "Я хочу изучить машинное обучение. У меня есть базовые "
    "знания Python и два часа свободного времени в день, "
    "но я не знаю, с чего начать.",

    "Я заказала ноутбук неделю назад. Доставка была обещана "
    "вчера, но заказ до сих пор не пришёл, а служба поддержки "
    "не отвечает.",

    "Мне нужно организовать командную встречу на следующей "
    "неделе. В команде пять человек, все работают удалённо "
    "и находятся в разных часовых поясах."
]


# Тестовые тексты третьего дня
DAY3_TEST_TEXTS = TEST_TEXTS + [
    "Ура! Сегодня я завершила свой проект и очень довольна "
    "результатом. Просто хочу поделиться радостью.",

    "Объясни, чем обучение с учителем отличается от обучения "
    "без учителя. Нужен короткий ответ с примером."
]


# Тестовые тексты четвёртого дня
ROUTING_TESTS = [
    (
        "После обновления приложение перестало загружать файлы. "
        "Появляется ошибка 500. Как устранить проблему?",
        "support",
        "Восстановить загрузку файлов"
    ),
    (
        "Приложение зависает при отправке отчёта. "
        "Как определить причину и восстановить работу?",
        "support",
        "Устранить зависание приложения"
    ),
    (
        "Мне понравился новый интерфейс, особенно поиск. "
        "Хочу оставить положительный отзыв.",
        "feedback",
        "Поделиться положительным отзывом"
    ),
    (
        "Пользуюсь сервисом каждый день. Предлагаю добавить "
        "тёмную тему для более комфортной работы вечером.",
        "feedback",
        "Предложить новую функцию"
    ),
    (
        "Заказала ноутбук неделю назад. Доставка задерживается, "
        "а служба поддержки не отвечает. Я недовольна.",
        "complaint",
        "Добиться решения проблемы с доставкой"
    ),
    (
        "С меня дважды списали оплату за подписку. "
        "Я недовольна и хочу вернуть лишнюю сумму.",
        "complaint",
        "Вернуть повторно списанные деньги"
    ),
    (
        "Хочу купить ноутбук для работы с Python. "
        "Мой бюджет 80000 рублей. Какие характеристики выбрать?",
        "sales",
        "Подобрать ноутбук для покупки"
    ),
    (
        "Рассматриваю покупку годовой подписки. "
        "Чем отличаются тарифы и есть ли пробный период?",
        "sales",
        "Узнать условия покупки подписки"
    ),
    (
        "Объясни разницу между обучением с учителем "
        "и обучением без учителя.",
        "general_question",
        "Получить объяснение двух видов обучения"
    ),
    (
        "Мне нужно организовать встречу команды из пяти "
        "человек, работающих в разных часовых поясах.",
        "general_question",
        "Спланировать командную встречу"
    )
]


if __name__ == "__main__":
    results = []
    valid_count = 0
    category_matches = 0

    for i, (text, expected_category, expected_intent) in enumerate(
        ROUTING_TESTS, start=1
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
            result = process_text(text, show_route=True)
            valid_count += 1

            category_ok = result["category"] == expected_category
            category_matches += int(category_ok)

            record["response"] = result
            record["category_match"] = category_ok

            print(f"Категория совпала: {category_ok}")
            print(f"Ожидаемый intent: {expected_intent}")
            print(f"Полученный intent: {result['intent']}")
            print(f"Ответ: {result['final_answer']}")

        except ResponseValidationError as error:
            record["error"] = str(error)
            print(f"Ошибка валидации: {error}")

        except APIError as error:
            record["error"] = type(error).__name__
            print(f"Ошибка API: {type(error).__name__}")

        results.append(record)

        if i < len(ROUTING_TESTS):
            time.sleep(15)

    total = len(ROUTING_TESTS)

    print("\n--- Итоги ---")
    print(f"Валидные ответы: {valid_count}/{total}")
    print(f"Совпадение категорий: {category_matches}/{total}")

    with open("results/routing_results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=4)

    print("Результаты сохранены в results/routing_results.json")