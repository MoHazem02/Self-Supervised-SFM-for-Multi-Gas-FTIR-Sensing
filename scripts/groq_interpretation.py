"""Groq-backed interpretation of already-thresholded gas predictions."""
from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any, Optional, Union


DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
GROQ_BASE_URL = "https://api.groq.com"
REQUEST_TIMEOUT_SECONDS = 20.0
MAX_COMPLETION_TOKENS = 4096
MAX_LLM_CONTEXT_PREDICTIONS = 8
MAX_RESPONSE_LIST_ITEMS = 4
TEMPERATURE = 0.2

SAFETY_DISCLAIMER = (
    "These are experimental model outputs, not confirmed detections. "
    "The detector's test precision was 0.0677 and it is not validated for "
    "safety-critical use. Do not use this output alone to assess exposure or safety."
)

_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "mixture_summary": {"type": "string"},
        "warnings": {"type": "array", "items": {"type": "string"}},
        "practical_recommendations": {
            "type": "array",
            "items": {"type": "string"},
        },
        "uncertainty_disclaimer": {"type": "string"},
    },
    "required": [
        "mixture_summary",
        "warnings",
        "practical_recommendations",
        "uncertainty_disclaimer",
    ],
}

_FORBIDDEN_CLAIMS = re.compile(
    r"\b(?:"
    r"(?:is|are|appears?|seems?|looks?|remains|considered|classified|proven)"
    r"\s+(?:not\s+)?(?:safe|harmless|non[- ]?hazardous|clean|dangerous|hazardous|toxic)"
    r"|(?:safe|harmless|non[- ]?hazardous|clean|dangerous|hazardous|toxic)"
    r"\s+(?:environment|air|mixture|sample|site|gas|compound|reading)"
    r"|(?:confirmed|definitely|certainly)\s+(?:gas\s+)?(?:presence|absence|detection)"
    r"|(?:gas|compound|component)\s+(?:is\s+)?(?:confirmed|definitely\s+present|absent|undetected)"
    r"|no\s+(?:gas|compound|component)\s+(?:was\s+)?(?:detected|present|found)"
    r"|(?:exposure\s+limit|toxicity|lethal|poisonous|symptom|evacuate|health\s+risk)"
    r")\b",
    re.IGNORECASE,
)
_NUMERIC_CLAIMS = re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?\s*(?:ppm|%|percent)\b", re.I)
_NUMERIC_LITERALS = re.compile(r"(?<![A-Za-z])(?:\d+\.\d+|\d+)(?![A-Za-z])")
_ELEMENT_SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu "
    "Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs "
    "Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl "
    "Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh "
    "Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()
_CHEMICAL_FORMULA = re.compile(
    r"(?<![A-Za-z0-9])(?=[A-Za-z0-9]*\d)(?:"
    + "|".join(sorted(_ELEMENT_SYMBOLS, key=len, reverse=True))
    + r")(?:[1-9]\d*)?(?:(?:"
    + "|".join(sorted(_ELEMENT_SYMBOLS, key=len, reverse=True))
    + r")(?:[1-9]\d*)?)*(?![A-Za-z0-9])"
)


def build_prediction_payload(
    explanation: Mapping[str, Any],
    thresholds: Union[Sequence[float], Mapping[int, float]],
    detection_ids: Sequence[int],
) -> dict[str, Any]:
    """Build a bounded structured request from thresholded predictions only."""
    predicted_gases = explanation.get("predicted_gases")
    if not isinstance(predicted_gases, list):
        raise ValueError("explanation must contain a predicted_gases list.")

    gas_ids = [int(gas_id) for gas_id in detection_ids]
    if len(gas_ids) != len(set(gas_ids)):
        raise ValueError("detection_ids must be unique.")
    if isinstance(thresholds, Mapping):
        threshold_by_id = {int(gas_id): float(value) for gas_id, value in thresholds.items()}
    else:
        if len(thresholds) != len(gas_ids):
            raise ValueError("Threshold count must match detection_ids.")
        threshold_by_id = {
            gas_id: float(value) for gas_id, value in zip(gas_ids, thresholds)
        }

    index_by_id = {gas_id: index for index, gas_id in enumerate(gas_ids)}
    records: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for gas in predicted_gases:
        if not isinstance(gas, Mapping):
            raise ValueError("Each predicted gas must be a mapping.")
        component_id = int(gas["component_id"])
        if component_id not in index_by_id or component_id in seen_ids:
            raise ValueError(f"Unexpected or duplicate predicted component ID {component_id}.")
        seen_ids.add(component_id)
        threshold = threshold_by_id.get(component_id)
        if threshold is None or not math.isfinite(threshold) or not 0.0 < threshold < 1.0:
            raise ValueError(f"Missing or invalid selected threshold for component {component_id}.")

        probability = float(gas["probability"])
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError(f"Invalid presence probability for component {component_id}.")
        if probability < threshold:
            raise ValueError(
                f"Component {component_id} was not above its selected threshold."
            )

        raw_ppm = gas.get("estimated_ppm")
        concentration_ppm: Optional[float] = None
        if raw_ppm is not None:
            candidate_ppm = float(raw_ppm)
            if math.isfinite(candidate_ppm) and candidate_ppm > 0.0:
                concentration_ppm = candidate_ppm

        records.append(
            {
                "component_id": component_id,
                "gas_name": str(gas["name"]),
                "prediction_status": "experimental_model_prediction_not_confirmed",
                "presence_probability": probability,
                "selected_threshold": threshold,
                "relative_probability_to_threshold": probability / threshold,
                "threshold_selected_using": "validation",
                "estimated_concentration_ppm": concentration_ppm,
                "regression_estimate_available": concentration_ppm is not None,
                "regression_unavailable_reason": (
                    None
                    if concentration_ppm is not None
                    else "No finite positive ppm regression estimate is available."
                ),
            }
        )

    ranked_predictions = sorted(
        records,
        key=lambda record: record["relative_probability_to_threshold"],
        reverse=True,
    )
    llm_predictions = ranked_predictions[:MAX_LLM_CONTEXT_PREDICTIONS]
    return {
        "model_performance": {
            "test_macro_f1": 0.1179,
            "test_micro_f1": 0.1212,
            "test_precision": 0.0677,
            "test_recall": 0.5772,
            "interpretation": (
                "Low test precision means false-positive predictions are common; "
                "these scores are experimental and not safety validated."
            ),
        },
        "limitations": [
            "Predicted gases are model outputs, not confirmed composition.",
            "The detector has a substantial false-positive rate.",
            "Concentration estimates are not calibrated safety measurements.",
            "No raw spectra are included in this request.",
        ],
        "predictions": records,
        "llm_context": {
            "total_thresholded_prediction_count": len(records),
            "omitted_from_llm_context_count": len(records) - len(llm_predictions),
            "predictions": llm_predictions,
        },
    }


def _validate_response(
    value: Any, allowed_gas_names: Sequence[str] = ()
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("The LLM response must be a JSON object.")
    required_keys = {
        "mixture_summary",
        "warnings",
        "practical_recommendations",
        "uncertainty_disclaimer",
    }
    if set(value) != required_keys:
        raise ValueError("The LLM response has missing or unexpected fields.")

    def contains_unsupported_number(text: str) -> bool:
        numeric_check_text = text
        for gas_name in allowed_gas_names:
            if gas_name:
                numeric_check_text = re.sub(
                    re.escape(gas_name), "", numeric_check_text, flags=re.IGNORECASE
                )
        numeric_check_text = _CHEMICAL_FORMULA.sub("", numeric_check_text)
        return bool(
            _NUMERIC_CLAIMS.search(numeric_check_text)
            or _NUMERIC_LITERALS.search(numeric_check_text)
        )

    def checked_text(text: Any, label: str, max_length: int) -> str:
        if not isinstance(text, str) or not text.strip() or len(text) > max_length:
            raise ValueError(f"{label} must be a non-empty string under {max_length} characters.")
        safety_match = _FORBIDDEN_CLAIMS.search(text)
        if safety_match:
            raise ValueError(
                f"{label} contains prohibited safety phrase {safety_match.group(0)!r}."
            )
        if contains_unsupported_number(text):
            raise ValueError(f"{label} contains an unsupported numeric claim.")
        return text.strip()

    summary = checked_text(value["mixture_summary"], "mixture_summary", 400)
    disclaimer = checked_text(value["uncertainty_disclaimer"], "uncertainty_disclaimer", 300)

    warnings = value["warnings"]
    if not isinstance(warnings, list):
        raise ValueError("warnings must be an array of strings.")
    if len(warnings) > MAX_RESPONSE_LIST_ITEMS:
        raise ValueError("warnings must contain at most four items.")
    validated_warnings = [
        checked_text(item, "warning", 300) for item in warnings
    ]

    recommendations = value["practical_recommendations"]
    if not isinstance(recommendations, list):
        raise ValueError("practical_recommendations must be an array of strings.")
    if len(recommendations) > MAX_RESPONSE_LIST_ITEMS:
        raise ValueError("practical_recommendations must contain at most four items.")
    validated_recommendations = [
        checked_text(item, "recommendation", 500) for item in recommendations
    ]
    return {
        "mixture_summary": summary,
        "warnings": validated_warnings,
        "practical_recommendations": validated_recommendations,
        "uncertainty_disclaimer": disclaimer,
    }


def _merge_unique_items(
    primary: Sequence[str], secondary: Sequence[str], limit: int
) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for item in (*primary, *secondary):
        key = item.strip().casefold()
        if key and key not in seen:
            merged.append(item)
            seen.add(key)
        if len(merged) == limit:
            break
    return merged


def _combine_uncertainty_disclaimers(generated: str) -> str:
    fixed = SAFETY_DISCLAIMER.strip()
    generated = generated.strip()
    generated_words = set(re.findall(r"[a-z]+", generated.casefold()))
    fixed_words = set(re.findall(r"[a-z]+", fixed.casefold()))
    overlap = len(generated_words & fixed_words) / max(
        1, min(len(generated_words), len(fixed_words))
    )
    if not generated or overlap >= 0.6:
        return fixed
    return f"{generated} {fixed}"


def _build_llm_request_context(payload: Mapping[str, Any]) -> dict[str, Any]:
    context = payload["llm_context"]
    return {
        "model_performance": payload["model_performance"],
        "limitations": payload["limitations"],
        "total_thresholded_prediction_count": context[
            "total_thresholded_prediction_count"
        ],
        "omitted_from_llm_context_count": context[
            "omitted_from_llm_context_count"
        ],
        "predictions": context["predictions"],
    }


def _safety_guidance(predictions: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str]]:
    warnings = [
        "All listed gases are experimental model predictions, not confirmed detections.",
        "This model is not validated for safety-critical use; do not use it alone to assess exposure or safety.",
        "Follow applicable site procedures and verify concerns using suitable calibrated detection equipment.",
    ]
    recommendations = [
        "Treat the output as a prompt for independent verification, not as a diagnosis of the environment."
    ]
    if not predictions:
        warnings.append(
            "No thresholded prediction does not establish that the environment is safe or gas-free."
        )
    co2_predicted = any(
        "co2" in str(record.get("gas_name", "")).casefold()
        or "carbondioxide" in str(record.get("gas_name", "")).casefold()
        for record in predictions
    )
    if co2_predicted:
        recommendations.append(
            "For a CO2-related prediction, consider checking ventilation and verify any elevated reading with calibrated equipment."
        )
    return warnings, recommendations


def _fallback_result(
    payload: Mapping[str, Any],
    deterministic_explanation: Mapping[str, Any],
    reason: str,
    model: str,
    rate_limit: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    predictions = payload["predictions"]
    observations = [
        {
            "component_id": record["component_id"],
            "name": record["gas_name"],
            "observation": (
                "The thresholded model output includes this experimental prediction."
            ),
        }
        for record in predictions
    ]
    warnings, recommendations = _safety_guidance(predictions)
    result: dict[str, Any] = {
        "source": "deterministic_fallback",
        "model": model,
        "summary": str(deterministic_explanation.get("summary", "")),
        "gas_observations": observations,
        "predicted_gases": [dict(record) for record in predictions],
        "total_thresholded_prediction_count": len(predictions),
        "omitted_from_llm_context_count": payload.get("llm_context", {}).get(
            "omitted_from_llm_context_count", 0
        ),
        "warnings": warnings,
        "recommendations": recommendations,
        "uncertainty_disclaimer": SAFETY_DISCLAIMER,
        "fallback_reason": reason,
    }
    if rate_limit:
        result["rate_limit"] = dict(rate_limit)
    return result


def _prediction_observations(
    predictions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            **dict(record),
            "observation": (
                "The thresholded model output includes this experimental prediction."
            ),
        }
        for record in predictions
    ]


def _sanitize_diagnostic_message(
    message: str, api_key: str, max_length: Optional[int] = 500
) -> str:
    message = message.replace("\r", " ").replace("\n", " ").strip()
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    message = re.sub(
        r"(?i)(?:request\s+)?headers?\s*[:=]\s*\{[^}]*\}",
        "[REDACTED HEADERS]",
        message,
    )
    message = re.sub(
        r"(?i)\b(authorization|proxy-authorization|x-api-key|api[_ -]?key|"
        r"access[_ -]?token|password|client[_ -]?secret)\b\s*[:=]\s*"
        r"(['\"]?)(?:bearer\s+)?[^,\s;'\"}]+",
        r"\1=[REDACTED]",
        message,
    )
    message = re.sub(
        r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+",
        "Bearer [REDACTED]",
        message,
    )
    message = re.sub(r"\bgsk_[A-Za-z0-9_-]+\b", "[REDACTED]", message)
    if max_length is not None:
        message = message[:max_length]
    return message or "Provider request failed without an error message."


def _sanitized_exception_message(error: BaseException, api_key: str) -> str:
    """Keep useful provider error context while removing credentials and headers."""
    return _sanitize_diagnostic_message(str(error), api_key)


def _failed_generation_schema_errors(value: Any) -> tuple[list[str], list[str]]:
    expected_types = {
        "mixture_summary": str,
        "warnings": list,
        "practical_recommendations": list,
        "uncertainty_disclaimer": str,
    }
    if not isinstance(value, dict):
        return [], ["response must be a JSON object"]

    keys = [str(key) for key in value]
    missing = sorted(set(expected_types) - set(keys))
    unexpected = sorted(set(keys) - set(expected_types))
    errors = [f"missing key: {key}" for key in missing]
    errors.extend(f"unexpected key: {key}" for key in unexpected)
    for key, expected_type in expected_types.items():
        if key in value and not isinstance(value[key], expected_type):
            errors.append(f"incorrect value type: {key} must be {expected_type.__name__}")
        elif key in value and expected_type is list:
            if any(not isinstance(item, str) for item in value[key]):
                errors.append(f"incorrect value type: {key} items must be strings")
    return keys, errors


def _provider_error_diagnostics(
    error: BaseException,
    api_key: str,
    request_options: Mapping[str, Any],
) -> dict[str, Any]:
    body = getattr(error, "body", None)
    error_body = body.get("error") if isinstance(body, Mapping) else None
    if not isinstance(error_body, Mapping):
        error_body = {}

    raw_generation = error_body.get("failed_generation")
    failed_generation = raw_generation if isinstance(raw_generation, str) else ""
    parsed_generation: Any = None
    parse_error: Optional[str] = None
    parseable = False
    if failed_generation:
        try:
            parsed_generation = json.loads(failed_generation)
            parseable = True
        except json.JSONDecodeError as json_error:
            parse_error = _sanitize_diagnostic_message(
                f"{json_error.msg} at line {json_error.lineno} column {json_error.colno}",
                api_key,
            )

    if parseable:
        keys, schema_errors = _failed_generation_schema_errors(parsed_generation)
    else:
        keys, schema_errors = [], []

    tail = _sanitize_diagnostic_message(
        failed_generation[-1200:], api_key, max_length=None
    ) if failed_generation else ""
    response_format = request_options.get("response_format")
    json_schema = (
        response_format.get("json_schema")
        if isinstance(response_format, Mapping)
        else None
    )
    json_schema = json_schema if isinstance(json_schema, Mapping) else {}
    return {
        "provider_error_code": error_body.get("code", getattr(error, "code", None)),
        "failed_generation_length": len(failed_generation),
        "failed_generation_tail": tail[-1200:],
        "failed_generation_json_parseable": parseable,
        "failed_generation_json_error": parse_error,
        "failed_generation_keys": [
            _sanitize_diagnostic_message(key, api_key, max_length=200)
            for key in keys
        ],
        "failed_generation_schema_errors": [
            _sanitize_diagnostic_message(item, api_key, max_length=300)
            for item in schema_errors
        ],
        "request_model": request_options.get("model"),
        "request_max_completion_tokens": request_options.get(
            "max_completion_tokens"
        ),
        "request_reasoning_effort": request_options.get("reasoning_effort"),
        "request_response_format_type": response_format.get("type")
        if isinstance(response_format, Mapping)
        else None,
        "request_json_schema_strict": json_schema.get("strict"),
    }


def _rate_limit_headers(error: BaseException) -> dict[str, str]:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if not isinstance(headers, Mapping):
        return {}
    wanted = {
        "retry-after",
        "x-ratelimit-limit-requests",
        "x-ratelimit-remaining-requests",
        "x-ratelimit-reset-requests",
        "x-ratelimit-limit-tokens",
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-reset-tokens",
    }
    return {
        str(key).lower(): str(value)
        for key, value in headers.items()
        if str(key).lower() in wanted
    }


def _safe_client_base_url(client: Any) -> Optional[str]:
    base_url = getattr(client, "base_url", None)
    if base_url is None:
        return None
    try:
        from urllib.parse import urlsplit, urlunsplit

        parsed = urlsplit(str(base_url))
        if not parsed.scheme or not parsed.hostname:
            return "[unavailable]"
        host = parsed.hostname
        if parsed.port is not None:
            host = f"{host}:{parsed.port}"
        return urlunsplit((parsed.scheme, host, parsed.path, "", ""))
    except (TypeError, ValueError):
        return "[unavailable]"


def interpret_prediction_with_groq(
    payload: Mapping[str, Any],
    deterministic_explanation: Mapping[str, Any],
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    client: Optional[Any] = None,
) -> dict[str, Any]:
    """Interpret one set of predictions with Groq, or return the safe fallback."""
    selected_model = model or os.environ.get("GROQ_MODEL") or DEFAULT_GROQ_MODEL
    selected_api_key = api_key or os.environ.get("GROQ_API_KEY")
    try:
        from pathlib import Path
        from dotenv import load_dotenv

        project_root = Path(__file__).resolve().parents[1]
        load_dotenv(project_root / ".env", override=False)

        selected_model = model or os.environ.get("GROQ_MODEL") or DEFAULT_GROQ_MODEL
        selected_api_key = api_key or os.environ.get("GROQ_API_KEY")
    except ImportError:
        pass

    if not selected_api_key:
        return _fallback_result(
            payload, deterministic_explanation, "missing_api_key", selected_model
        )

    if client is None:
        try:
            from groq import Groq
        except ImportError:
            return _fallback_result(
                payload, deterministic_explanation, "groq_sdk_not_installed", selected_model
            )
        client = Groq(
            api_key=selected_api_key,
            base_url=GROQ_BASE_URL,
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=0,
        )

    effective_base_url = _safe_client_base_url(client)
    request_context = _build_llm_request_context(payload)
    request_predictions = request_context["predictions"]
    messages = [
        {
                "role": "system",
                "content": (
                    "Return exactly one valid JSON object, with no Markdown, code fences, "
                    "commentary, or additional text. It must contain exactly these four keys: "
                    "mixture_summary (string), warnings (array of strings), "
                    "practical_recommendations (array of strings), and "
                    "uncertainty_disclaimer (string). Do not omit, rename, or add keys. "
                    "Use this structure, replacing the example values with concise text: "
                    '{"mixture_summary":"Cautious summary of the supplied experimental outputs.",'
                    '"warnings":[],"practical_recommendations":[],'
                    '"uncertainty_disclaimer":"These are experimental model outputs."} '
                    "Interpret only the supplied subset of experimental model predictions. "
                    "The subset may omit other thresholded predictions; the supplied total and "
                    "omitted counts are calculated and displayed separately by the application. "
                    "Do not repeat or reinterpret any numerical results. In all four generated "
                    "text fields, use qualitative wording only: no counts, percentages, probabilities, "
                    "threshold values, ratios, concentration values, ppm levels, or numerical ranges. "
                    "Chemical formulas and gas names containing digits, such as CO2, H2S, and C2H6, "
                    "are allowed exactly as labels. For mixture_summary, ONLY describe chemical "
                    "families represented by the supplied predictions, using neutral factual wording "
                    "(for example, 'Experimental predictions suggest sulfur-containing and "
                    "nitrogen-containing compounds.'). Do not make any statement about safety, "
                    "danger, toxicity, exposure, health risks, ventilation, operational decisions, "
                    "or whether the environment is safe or unsafe. Do not repeat the application's "
                    "deterministic safety warnings. Never confirm gas presence or absence, or invent "
                    "detections, concentrations, probabilities, health effects, exposure limits, or "
                    "other facts. Do not alter or repeat numeric predictions. The application adds "
                    "deterministic warnings and safety guidance separately, so set the warnings array "
                    "to [] and do not generate safety warnings. Recommendations may only suggest "
                    "reviewing these experimental outputs or independent verification; do not make "
                    "safety instructions. The application preserves and displays its deterministic "
                    "safety disclaimer separately."
                ),
        },
        {"role": "user", "content": json.dumps(request_context, allow_nan=False)},
    ]
    request_options: dict[str, Any] = {
        "model": selected_model,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "response_format": {"type": "json_object"},
    }
    if selected_model == DEFAULT_GROQ_MODEL:
        request_options["reasoning_effort"] = "none"
    try:
        response = client.chat.completions.create(**request_options)
    except Exception as error:
        status_code = getattr(error, "status_code", None)
        error_name = type(error).__name__
        if status_code == 429 or error_name == "RateLimitError":
            headers = _rate_limit_headers(error)
            fallback = _fallback_result(
                payload,
                deterministic_explanation,
                "rate_limited",
                selected_model,
                headers,
            )
            if effective_base_url is not None:
                fallback["client_base_url"] = effective_base_url
            return fallback
        if isinstance(error, (TimeoutError, ConnectionError)) or error_name in {
            "APITimeoutError",
            "APIConnectionError",
        }:
            fallback = _fallback_result(
                payload, deterministic_explanation, "network_or_timeout_error", selected_model
            )
            if effective_base_url is not None:
                fallback["client_base_url"] = effective_base_url
            return fallback
        if status_code is not None or type(error).__module__.startswith("groq"):
            fallback = _fallback_result(
                payload, deterministic_explanation, "provider_error", selected_model
            )
            fallback["provider_error_type"] = type(error).__name__
            provider_error_body = getattr(error, "body", None)
            error_details = (
                provider_error_body.get("error")
                if isinstance(provider_error_body, Mapping)
                else None
            )
            error_message = (
                error_details.get("message")
                if isinstance(error_details, Mapping)
                else str(error)
            )
            fallback["provider_error_message"] = _sanitize_diagnostic_message(
                str(error_message), selected_api_key
            )
            fallback.update(
                _provider_error_diagnostics(error, selected_api_key, request_options)
            )
            if effective_base_url is not None:
                fallback["client_base_url"] = effective_base_url
            return fallback
        raise

    response_finish_reason: Optional[str] = None
    parsed_response: Any = None
    try:
        choice = response.choices[0]
        finish_reason = getattr(choice, "finish_reason", None)
        if finish_reason is not None:
            response_finish_reason = str(finish_reason)
        message = choice.message
        content = message.content
        if response_finish_reason in {"length", "max_tokens"}:
            raise ValueError(
                "Groq stopped at its completion token limit; the structured response may be truncated."
            )
        if not isinstance(content, str):
            refusal = getattr(message, "refusal", None)
            if refusal:
                raise ValueError("Groq returned a refusal instead of JSON content.")
            raise ValueError("Groq returned no JSON response content.")
        parsed_response = json.loads(content)
        validated = _validate_response(
            parsed_response,
            [record["gas_name"] for record in request_predictions],
        )
    except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        fallback = _fallback_result(
            payload, deterministic_explanation, "invalid_json_or_schema", selected_model
        )
        fallback["response_error_type"] = type(error).__name__
        fallback["response_error_message"] = _sanitize_diagnostic_message(
            str(error), selected_api_key
        )
        if (
            isinstance(error, ValueError)
            and "mixture_summary contains prohibited safety phrase" in str(error)
            and isinstance(parsed_response, dict)
        ):
            rejected_summary = parsed_response.get("mixture_summary")
            if isinstance(rejected_summary, str):
                summary_match = _FORBIDDEN_CLAIMS.search(rejected_summary)
                fallback["rejected_mixture_summary"] = _sanitize_diagnostic_message(
                    rejected_summary, selected_api_key, max_length=500
                )
                fallback["response_validation_rule"] = (
                    "prohibited safety phrase matched: "
                    + (
                        _sanitize_diagnostic_message(
                            summary_match.group(0), selected_api_key, max_length=100
                        )
                        if summary_match
                        else "mixture_summary safety-claim rule"
                    )
                )
        if response_finish_reason is not None:
            fallback["response_finish_reason"] = response_finish_reason
        if effective_base_url is not None:
            fallback["client_base_url"] = effective_base_url
        return fallback

    warnings, deterministic_recommendations = _safety_guidance(payload["predictions"])
    warnings = _merge_unique_items(
        warnings, validated["warnings"], MAX_RESPONSE_LIST_ITEMS
    )
    recommendations = _merge_unique_items(
        deterministic_recommendations,
        validated["practical_recommendations"],
        MAX_RESPONSE_LIST_ITEMS,
    )
    uncertainty_disclaimer = _combine_uncertainty_disclaimers(
        validated["uncertainty_disclaimer"]
    )
    result = {
        "source": "groq",
        "model": selected_model,
        "summary": validated["mixture_summary"],
        "gas_observations": _prediction_observations(payload["predictions"]),
        "predicted_gases": [dict(record) for record in payload["predictions"]],
        "total_thresholded_prediction_count": len(payload["predictions"]),
        "omitted_from_llm_context_count": payload["llm_context"][
            "omitted_from_llm_context_count"
        ],
        "warnings": warnings,
        "recommendations": recommendations,
        "uncertainty_disclaimer": uncertainty_disclaimer,
    }
    if effective_base_url is not None:
        result["client_base_url"] = effective_base_url
    return result
