import json
from typing import Literal, Annotated
from pydantic import BaseModel, ConfigDict, Field, ValidationError


NonEmptyText = Annotated[str, Field(min_length=1)]


class StrictModel(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        str_strip_whitespace=True
    )


class MeaningResult(StrictModel):
    summary: NonEmptyText
    key_points: list[NonEmptyText] = Field(min_length=3, max_length=3)


class ClassificationResult(StrictModel):
    category: Literal[
        "support",
        "feedback",
        "complaint",
        "sales",
        "general_question"
    ]
    sentiment: Literal["positive", "negative", "neutral"]
    intent: NonEmptyText


class TextAnalysis(MeaningResult, ClassificationResult):
    pass


class LLMResponse(TextAnalysis):
    final_answer: NonEmptyText


class SelfCheckResult(StrictModel):
    contradictions: list[NonEmptyText]
    missing_details: list[NonEmptyText]
    unsupported_claims: list[NonEmptyText]


class ChainResult(LLMResponse):
    self_check: SelfCheckResult
    needs_revision: bool


class ResponseValidationError(ValueError):
    pass


def validate_data(
    data: object,
    schema: type[BaseModel] = LLMResponse
) -> BaseModel:

    try:
        return schema.model_validate(data)

    except ValidationError as error:
        messages = []

        for item in error.errors():
            field = ".".join(map(str, item["loc"])) or "ответ"
            messages.append(f"{field}: {item['msg']}")

        raise ResponseValidationError(
            "Ответ не соответствует схеме: " + "; ".join(messages)
        ) from error


def validate_response(
    raw_response: str,
    schema: type[BaseModel] = LLMResponse
) -> BaseModel:

    try:
        data = json.loads(raw_response)

    except json.JSONDecodeError as error:
        raise ResponseValidationError(
            f"Некорректный JSON: строка {error.lineno}, "
            f"позиция {error.colno}. {error.msg}"
        ) from error

    return validate_data(data, schema)