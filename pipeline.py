import logging

from openai import APIError
from schemas import ResponseValidationError

from prompts import (
    build_meaning_prompt,
    build_classification_prompt,
    build_final_prompt,
    build_self_check_prompt,
    GENERATION_SYSTEM_PROMPT,
    SELF_CHECK_SYSTEM_PROMPT
)

from schemas import (
    MeaningResult,
    ClassificationResult,
    TextAnalysis,
    LLMResponse,
    SelfCheckResult,
    ChainResult,
    validate_data
)

from router import get_routing_prompt

from guardrails import (
    validate_structured_response,
    validate_text_response
)

from resilience import call_with_fallback


logger = logging.getLogger(__name__)

MAX_SUMMARY_WORDS = 30
MAX_ANSWER_WORDS = 60


def _run_pipeline(text: str, progress: dict) -> dict:

    # Шаг 1. Extract meaning

    progress["stage"] = "extract_meaning"

    logger.info("[1/5] Extract meaning")

    meaning = call_with_fallback(
        prompt=build_meaning_prompt(text),
        validator=lambda raw: validate_structured_response(
            raw,
            MeaningResult,
            word_limits={"summary": MAX_SUMMARY_WORDS}
        ),
        json_mode=True,
        stage_name="Extract meaning"
    )

    progress["fields"].update(meaning)

    logger.info("Summary: %s", meaning["summary"])

    # Шаг 2. Classify request

    progress["stage"] = "classify_request"

    logger.info("[2/5] Classify request")

    classification = call_with_fallback(
        prompt=build_classification_prompt(text, meaning),
        validator=lambda raw: validate_structured_response(
            raw,
            ClassificationResult
        ),
        json_mode=True,
        stage_name="Classify request"
    )

    progress["fields"].update(classification)

    logger.info("Category: %s", classification["category"])
    logger.info("Intent: %s", classification["intent"])

    # Шаг 3. Build structured fields

    progress["stage"] = "build_structured_fields"

    logger.info("[3/5] Build structured fields")

    analysis = validate_data(
        {**meaning, **classification},
        TextAnalysis
    ).model_dump()

    # Шаг 4. Generate final answer

    progress["stage"] = "generate_final_answer"

    logger.info("[4/5] Generate final answer")

    routing_prompt = get_routing_prompt(
        analysis["category"]
    )

    logger.info("Selected route: %s", analysis["category"])
    logger.info("Routing instruction: %s", routing_prompt)

    final_answer = call_with_fallback(
        prompt=build_final_prompt(text, analysis),
        validator=lambda raw: validate_text_response(
            raw,
            max_words=MAX_ANSWER_WORDS
        ),
        system_prompt=(
            GENERATION_SYSTEM_PROMPT + "\n" + routing_prompt
        ),
        stage_name="Generate final answer"
    )

    result = validate_data(
        {
            **analysis,
            "final_answer": final_answer
        },
        LLMResponse
    ).model_dump()

    # Шаг 5. Self-check

    progress["stage"] = "self_check"

    logger.info("[5/5] Self-check")

    self_check = call_with_fallback(
        prompt=build_self_check_prompt(text, result),
        validator=lambda raw: validate_structured_response(
            raw,
            SelfCheckResult
        ),
        system_prompt=SELF_CHECK_SYSTEM_PROMPT,
        json_mode=True,
        stage_name="Self-check"
    )

    needs_revision = any([
        self_check["contradictions"],
        self_check["missing_details"],
        self_check["unsupported_claims"]
    ])

    logger.info("Self-check: %s", self_check)
    logger.info("Needs revision: %s", needs_revision)

    final_result = validate_data(
        {
            **result,
            "self_check": self_check,
            "needs_revision": needs_revision
        },
        ChainResult
    ).model_dump()

    logger.info("Pipeline completed successfully")

    return final_result

def run_pipeline(text: str) -> dict:

    text = validate_text_response(
        text,
        field_name="Входной текст"
    )

    progress = {
        "stage": "initialization",
        "fields": {}
    }

    try:
        return _run_pipeline(text, progress)

    except (ResponseValidationError, APIError) as error:

        logger.error(
            "Pipeline error: этап %s, ошибка %s",
            progress["stage"],
            type(error).__name__
        )

        logger.warning(
            "Переходим в резервный режим"
        )

        fields = progress["fields"]

        return {
            "status": "degraded",
            "failed_stage": progress["stage"],
            "error": type(error).__name__,

            "summary": fields.get("summary"),
            "key_points": fields.get("key_points"),

            "category": fields.get("category"),
            "sentiment": fields.get("sentiment"),
            "intent": fields.get("intent"),

            "final_answer": (
                "Не удалось полностью обработать запрос. "
                "Попробуйте повторить его позже."
            ),

            "self_check": None,
            "needs_revision": True
        }