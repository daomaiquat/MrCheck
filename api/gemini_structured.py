"""Shared request and response format for Gemini structured output."""
import httpx
from pydantic import BaseModel

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models"


class StructuredResponseError(ValueError):
    pass


def generation_payload(system: str, content: str, thinking: str, schema: type[BaseModel]) -> dict:
    return {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": content}]}],
        "generationConfig": {
            "temperature": 0, "maxOutputTokens": 2048,
            "thinkingConfig": {"thinkingLevel": thinking},
            "responseFormat": {"text": {"mimeType": "APPLICATION_JSON", "schema": schema.model_json_schema()}},
        },
    }


def parse_generation(response: httpx.Response, schema: type[BaseModel]):
    response.raise_for_status()
    body = response.json()
    if body.get("promptFeedback", {}).get("blockReason"):
        raise StructuredResponseError("blocked_response")
    candidate = body["candidates"][0]
    finish = candidate.get("finishReason")
    if finish != "STOP":
        if finish == "MAX_TOKENS":
            raise StructuredResponseError("output_truncated")
        if finish in {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "RECITATION"}:
            raise StructuredResponseError("blocked_response")
        raise StructuredResponseError("invalid_response")
    raw = "".join(part.get("text", "") for part in candidate["content"]["parts"] if not part.get("thought"))
    return schema.model_validate_json(raw)


def failure_reason(error: Exception) -> str:
    if isinstance(error, StructuredResponseError):
        return str(error)
    if isinstance(error, httpx.TimeoutException):
        return "timeout"
    if isinstance(error, httpx.HTTPStatusError):
        code = error.response.status_code
        return "rate_limit" if code == 429 else "auth_error" if code in {401, 403} else "provider_error"
    if isinstance(error, httpx.HTTPError):
        return "transport_error"
    return "invalid_response"
