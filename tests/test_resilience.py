import json
import unittest
import httpx

from types import SimpleNamespace
from unittest.mock import patch
from openai import APIConnectionError

from llm_client import call_llm
from resilience import call_with_fallback
from pipeline import run_pipeline

from guardrails import (
    validate_text_response,
    validate_structured_response
)

from schemas import (
    MeaningResult,
    ResponseValidationError
)


VALID_MEANING = {
    "summary": "Пользователь хочет вернуть деньги.",
    "key_points": [
        "Произошло двойное списание",
        "Пользователь недоволен",
        "Необходим возврат денег"
    ]
}

VALID_JSON = json.dumps(
    VALID_MEANING,
    ensure_ascii=False
)


class TestResilience(unittest.TestCase):

    # Тест 1. Пустой ответ

    def test_empty_response(self):

        with patch(
            "resilience.call_llm",
            side_effect=["", "Корректный ответ."]
        ) as mock:

            result = call_with_fallback(
                prompt="Тест",
                validator=validate_text_response
            )

            self.assertEqual(result, "Корректный ответ.")
            self.assertEqual(mock.call_count, 2)

    # Тест 2. Невалидный JSON

    def test_invalid_json(self):

        with patch(
            "resilience.call_llm",
            side_effect=["Это не JSON", VALID_JSON]
        ) as mock:

            result = call_with_fallback(
                prompt="Тест",
                validator=lambda raw: validate_structured_response(
                    raw, MeaningResult
                ),
                json_mode=True
            )

            self.assertEqual(result, VALID_MEANING)
            self.assertEqual(mock.call_count, 2)

    # Тест 3. Пропущенное поле

    def test_missing_field(self):

        invalid_json = json.dumps({
            "summary": "Краткое описание"
        })

        with patch(
            "resilience.call_llm",
            side_effect=[invalid_json, VALID_JSON]
        ) as mock:

            result = call_with_fallback(
                prompt="Тест",
                validator=lambda raw: validate_structured_response(
                    raw, MeaningResult
                ),
                json_mode=True
            )

            self.assertEqual(result, VALID_MEANING)
            self.assertEqual(mock.call_count, 2)

    # Тест 4. Слишком длинный ответ

    def test_long_response(self):

        with patch(
            "resilience.call_llm",
            side_effect=[
                "Это слишком длинный ответ модели.",
                "Короткий ответ."
            ]
        ) as mock:

            result = call_with_fallback(
                prompt="Тест",
                validator=lambda raw: validate_text_response(
                    raw, max_words=2
                )
            )

            self.assertEqual(result, "Короткий ответ.")
            self.assertEqual(mock.call_count, 2)

    # Тест 5. Временная ошибка API

    def test_api_retry(self):

        error = APIConnectionError(
            request=httpx.Request(
                "POST", "https://example.com"
            )
        )

        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Успешный ответ"
                    )
                )
            ]
        )

        with patch(
            "llm_client.client.chat.completions.create",
            side_effect=[error, response]
        ) as mock:

            with patch("llm_client.time.sleep"):

                result = call_llm("Тест")

            self.assertEqual(result, "Успешный ответ")
            self.assertEqual(mock.call_count, 2)

    # Тест 6. Все попытки API исчерпаны

    def test_api_unavailable(self):

        error = APIConnectionError(
            request=httpx.Request(
                "POST", "https://example.com"
            )
        )

        with patch(
            "llm_client.client.chat.completions.create",
            side_effect=error
        ) as mock:

            with patch("llm_client.time.sleep"):

                with self.assertRaises(APIConnectionError):
                    call_llm("Тест")

            self.assertEqual(mock.call_count, 3)

    # Тест 7. Fallback тоже не помог

    def test_fallback_failed(self):

        with patch(
            "resilience.call_llm",
            side_effect=["", ""]
        ) as mock:

            with self.assertRaises(ResponseValidationError):

                call_with_fallback(
                    prompt="Тест",
                    validator=validate_text_response
                )

            self.assertEqual(mock.call_count, 2)

    # Тест 8. Частичный сбой пайплайна

    def test_partial_pipeline_failure(self):

        with patch(
            "pipeline.call_with_fallback",
            side_effect=[
                VALID_MEANING,
                ResponseValidationError("Тестовая ошибка")
            ]
        ):

            result = run_pipeline(
                "С меня дважды списали деньги."
            )

            self.assertEqual(result["status"], "degraded")

            self.assertEqual(
                result["failed_stage"],
                "classify_request"
            )

            self.assertEqual(
                result["summary"],
                VALID_MEANING["summary"]
            )

            self.assertEqual(
                result["key_points"],
                VALID_MEANING["key_points"]
            )

            self.assertIsNone(result["category"])
            self.assertIsNone(result["self_check"])
            self.assertTrue(result["needs_revision"])


if __name__ == "__main__":
    unittest.main(verbosity=2)