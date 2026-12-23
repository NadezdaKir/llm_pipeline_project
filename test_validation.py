import json

from schemas import validate_response, ResponseValidationError


VALID_RESPONSE = {
    "summary": "Доставка задерживается.",
    "category": "complaint",
    "sentiment": "negative",
    "key_points": [
        "Заказ оформлен",
        "Срок доставки прошёл",
        "Поддержка не отвечает"
    ],
    "final_answer": "Уточните статус заказа.",
    "intent": "Уточнить статус доставки"
}

missing_field = VALID_RESPONSE.copy()
missing_field.pop("final_answer")

wrong_type = {
    **VALID_RESPONSE,
    "key_points": "Заказ не доставлен"
}

wrong_sentiment = {
    **VALID_RESPONSE,
    "sentiment": "angry"
}

TEST_CASES = [
    ("Корректный JSON", json.dumps(VALID_RESPONSE), True),
    ("Сломанный JSON", '{"summary": "Текст"', False),
    ("Пропущенное поле", json.dumps(missing_field), False),
    ("Неправильный тип", json.dumps(wrong_type), False),
    ("Недопустимое значение", json.dumps(wrong_sentiment), False)
]


if __name__ == "__main__":
    for name, raw_response, expected_valid in TEST_CASES:
        print(f"\n--- {name} ---")

        try:
            validate_response(raw_response)
            actual_valid = True
            print("Данные прошли валидацию")

        except ResponseValidationError as error:
            actual_valid = False
            print(error)

        if actual_valid == expected_valid:
            print("PASS")
        else:
            print("FAIL")