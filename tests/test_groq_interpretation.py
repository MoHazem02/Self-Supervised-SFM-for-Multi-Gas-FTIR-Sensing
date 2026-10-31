import json
import os
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from scripts.groq_interpretation import (
    DEFAULT_GROQ_MODEL,
    GROQ_BASE_URL,
    MAX_COMPLETION_TOKENS,
    MAX_LLM_CONTEXT_PREDICTIONS,
    REQUEST_TIMEOUT_SECONDS,
    _RESPONSE_SCHEMA,
    _validate_response,
    build_prediction_payload,
    interpret_prediction_with_groq,
)


class FakeCompletions:
    def __init__(self, content=None, error=None, finish_reason="stop"):
        self.content = content
        self.error = error
        self.finish_reason = finish_reason
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            self.content
                            if isinstance(self.content, str)
                            else json.dumps(self.content)
                        )
                    ),
                    finish_reason=self.finish_reason,
                )
            ]
        )


class FakeClient:
    def __init__(self, completions):
        self.chat = SimpleNamespace(
            completions=completions,
        )


def make_explanation(gases):
    return {
        "summary": (
            "Predicted gas mixture." if gases else
            "No supported gas class exceeded its validation-selected detection threshold."
        ),
        "predicted_gases": gases,
    }


def make_response(_component_ids=()):
    return {
        "mixture_summary": "The experimental output lists the supplied predictions for cautious review.",
        "warnings": [],
        "practical_recommendations": [
            "Compare the output with an independent calibrated measurement."
        ],
        "uncertainty_disclaimer": (
            "These outputs are experimental and do not establish actual gas composition."
        ),
    }


class TestGroqInterpretation(unittest.TestCase):
    def setUp(self):
        self.api_key = "test-key-not-a-real-credential"
        self.dotenv_patcher = patch("dotenv.load_dotenv")
        self.dotenv_patcher.start()

    def tearDown(self):
        self.dotenv_patcher.stop()

    def interpret(self, explanation, thresholds, ids, response, error=None, model=None):
        payload = build_prediction_payload(explanation, thresholds, ids)
        completions = FakeCompletions(response, error)
        result = interpret_prediction_with_groq(
            payload,
            explanation,
            api_key=self.api_key,
            model=model,
            client=FakeClient(completions),
        )
        return payload, result, completions

    def test_co2_prediction_is_cautiously_interpreted_and_numbers_are_preserved(self):
        self.assertEqual(DEFAULT_GROQ_MODEL, "qwen/qwen3.8-27b")
        explanation = make_explanation(
            [
                {
                    "component_id": 7,
                    "name": "CarbonDioxide_CO2",
                    "probability": 0.62,
                    "estimated_ppm": 450.0,
                }
            ]
        )
        payload, result, completions = self.interpret(
            explanation, [0.5], [7], make_response([7])
        )
        self.assertEqual(result["source"], "groq")
        self.assertEqual(result["predicted_gases"], payload["predictions"])
        self.assertEqual(result["predicted_gases"][0]["estimated_concentration_ppm"], 450.0)
        self.assertTrue(any("ventilation" in item for item in result["recommendations"]))
        self.assertIn("not validated for safety-critical use", result["uncertainty_disclaimer"])
        self.assertLessEqual(len(result["warnings"]), 4)
        self.assertLessEqual(len(result["recommendations"]), 4)
        self.assertEqual(len(completions.calls), 1)
        self.assertEqual(completions.calls[0]["model"], DEFAULT_GROQ_MODEL)
        self.assertEqual(
            completions.calls[0]["response_format"], {"type": "json_object"}
        )
        self.assertEqual(completions.calls[0]["max_completion_tokens"], 4096)
        self.assertEqual(completions.calls[0]["reasoning_effort"], "none")
        self.assertNotIn("spectrum", completions.calls[0]["messages"][1]["content"].lower())

    def test_mixed_gas_predictions_keep_exact_component_ids(self):
        explanation = make_explanation(
            [
                {"component_id": 3, "name": "Acetaldehyde_C2H4O", "probability": 0.7},
                {"component_id": 8, "name": "CarbonMonoxide_CO", "probability": 0.8},
            ]
        )
        payload, result, _ = self.interpret(
            explanation, [0.4, 0.5], [3, 8], make_response([3, 8])
        )
        self.assertEqual(
            [item["component_id"] for item in payload["predictions"]], [3, 8]
        )
        self.assertEqual(
            [item["component_id"] for item in result["gas_observations"]], [3, 8]
        )
        self.assertTrue(all(item["estimated_concentration_ppm"] is None for item in payload["predictions"]))
        self.assertTrue(
            all(item["regression_estimate_available"] is False for item in payload["predictions"])
        )

    def test_empty_predictions_are_not_reported_as_safe(self):
        explanation = make_explanation([])
        payload = build_prediction_payload(explanation, [0.5], [7])
        result = interpret_prediction_with_groq(
            payload,
            explanation,
            api_key=None,
            client=None,
        )
        self.assertEqual(result["source"], "deterministic_fallback")
        self.assertTrue(any("does not establish" in item for item in result["warnings"]))
        self.assertEqual(result["predicted_gases"], [])

    def test_invalid_json_response_uses_fallback(self):
        explanation = make_explanation([])
        payload = build_prediction_payload(explanation, [0.5], [7])
        client = FakeClient(FakeCompletions())
        client.chat.completions.create = lambda **kwargs: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{invalid"))]
        )
        result = interpret_prediction_with_groq(
            payload, explanation, api_key=self.api_key, client=client
        )
        self.assertEqual(result["fallback_reason"], "invalid_json_or_schema")
        self.assertEqual(result["response_error_type"], "JSONDecodeError")
        self.assertIn("Expecting", result["response_error_message"])

    def test_response_with_unexpected_schema_field_is_rejected(self):
        response = make_response()
        response["includedPredictionStatements"] = []
        with self.assertRaisesRegex(ValueError, "missing or unexpected fields"):
            _validate_response(response)

    def test_missing_key_unexpected_key_wrong_type_and_empty_string_use_fallback(self):
        explanation = make_explanation([])
        invalid_responses = []

        missing_key = make_response()
        del missing_key["warnings"]
        invalid_responses.append((missing_key, "missing or unexpected fields"))

        unexpected_key = make_response()
        unexpected_key["extra"] = "not allowed"
        invalid_responses.append((unexpected_key, "missing or unexpected fields"))

        wrong_type = make_response()
        wrong_type["warnings"] = "must be an array"
        invalid_responses.append((wrong_type, "warnings must be an array"))

        empty_string = make_response()
        empty_string["mixture_summary"] = "  "
        invalid_responses.append((empty_string, "mixture_summary must be a non-empty"))

        for response, diagnostic in invalid_responses:
            with self.subTest(diagnostic=diagnostic):
                _, result, _ = self.interpret(
                    explanation, [0.5], [7], response
                )
                self.assertEqual(
                    result["fallback_reason"], "invalid_json_or_schema"
                )
                self.assertEqual(result["source"], "deterministic_fallback")
                self.assertIn(diagnostic, result["response_error_message"])

    def test_unsupported_safety_claim_is_rejected(self):
        explanation = make_explanation(
            [{"component_id": 7, "name": "CarbonDioxide_CO2", "probability": 0.7}]
        )
        response = make_response([7])
        response["mixture_summary"] = "The environment appears safe."
        _, result, _ = self.interpret(explanation, [0.5], [7], response)
        self.assertEqual(result["fallback_reason"], "invalid_json_or_schema")
        self.assertIn("appears safe", result["response_validation_rule"])
        self.assertEqual(
            result["rejected_mixture_summary"], response["mixture_summary"]
        )

    def test_neutral_chemical_family_summary_passes(self):
        response = make_response()
        response["mixture_summary"] = (
            "Experimental predictions suggest sulfur-containing and "
            "nitrogen-containing compounds."
        )
        validated = _validate_response(response)
        self.assertEqual(validated["mixture_summary"], response["mixture_summary"])

    def test_summary_safety_diagnostic_is_bounded_and_redacts_credentials(self):
        secret = "gsk_sensitive_example"
        response = make_response()
        response["mixture_summary"] = (
            f"The environment appears safe. Additional context {secret} "
            + ("x" * 180)
        )
        explanation = make_explanation([])
        _, result, _ = self.interpret(
            explanation, [0.5], [7], response
        )
        self.assertEqual(result["fallback_reason"], "invalid_json_or_schema")
        self.assertEqual(result["response_validation_rule"], "prohibited safety phrase matched: appears safe")
        self.assertLessEqual(len(result["rejected_mixture_summary"]), 500)
        self.assertNotIn(secret, result["rejected_mixture_summary"])

    def test_numeric_gas_formula_in_summary_is_allowed_when_grounded(self):
        gas_name = "1_3_Butadiene_C4H6"
        response = make_response([7])
        response["mixture_summary"] = (
            f"The experimental output includes {gas_name} for cautious review."
        )
        validated = _validate_response(response, [gas_name])
        self.assertIn(gas_name, validated["mixture_summary"])

    def test_common_chemical_formulas_with_digits_are_allowed_as_labels(self):
        response = make_response([])
        response["mixture_summary"] = (
            "The experimental output includes CO2, H2S, and C2H6 as labels for review."
        )
        validated = _validate_response(response)
        self.assertIn("CO2, H2S, and C2H6", validated["mixture_summary"])

    def test_qualitative_summary_passes_numeric_validation(self):
        response = make_response([])
        response["mixture_summary"] = (
            "The experimental outputs warrant cautious independent review."
        )
        self.assertEqual(
            _validate_response(response)["mixture_summary"],
            response["mixture_summary"],
        )

    def test_unsupported_numeric_claim_is_rejected_separately(self):
        response = make_response([])
        response["mixture_summary"] = (
            "The experimental output reports 12 ppm for cautious review."
        )
        with self.assertRaisesRegex(
            ValueError, "mixture_summary contains an unsupported numeric claim"
        ):
            _validate_response(response, [])

    def test_numeric_predictions_are_preserved_while_prompt_prohibits_numeric_prose(self):
        gases = [
            {
                "component_id": 7,
                "name": "CarbonDioxide_CO2",
                "probability": 0.62,
                "estimated_ppm": 450.0,
            },
            {
                "component_id": 8,
                "name": "HydrogenSulfide_H2S",
                "probability": 0.77,
                "estimated_ppm": 12.5,
            },
        ]
        explanation = make_explanation(gases)
        payload, result, completions = self.interpret(
            explanation, [0.5, 0.6], [7, 8], make_response()
        )
        self.assertEqual(len(payload["llm_context"]["predictions"]), 2)
        self.assertEqual(result["predicted_gases"], payload["predictions"])
        self.assertEqual(
            [record["presence_probability"] for record in result["predicted_gases"]],
            [0.62, 0.77],
        )
        self.assertEqual(
            [record["selected_threshold"] for record in result["predicted_gases"]],
            [0.5, 0.6],
        )
        self.assertEqual(
            [record["estimated_concentration_ppm"] for record in result["predicted_gases"]],
            [450.0, 12.5],
        )
        prompt = completions.calls[0]["messages"][0]["content"].lower()
        for phrase in (
            "no counts",
            "percentages",
            "probabilities",
            "threshold values",
            "ratios",
            "concentration values",
            "ppm levels",
            "numerical ranges",
            "displayed separately by the application",
            "do not repeat or reinterpret",
        ):
            self.assertIn(phrase, prompt)
        self.assertIn("set the warnings array to []", prompt)
        self.assertIn("application adds deterministic warnings", prompt)
        self.assertIn("do not generate safety warnings", prompt)
        self.assertIn("only describe chemical families", prompt)
        self.assertIn("sulfur-containing and nitrogen-containing compounds", prompt)
        self.assertIn("do not make any statement about safety", prompt)

    def test_llm_warnings_are_empty_while_deterministic_safety_guidance_remains(self):
        explanation = make_explanation(
            [{"component_id": 7, "name": "CarbonDioxide_CO2", "probability": 0.62}]
        )
        response = make_response()
        response["warnings"] = []
        _, result, completions = self.interpret(
            explanation, [0.5], [7], response
        )
        self.assertEqual(result["source"], "groq")
        self.assertEqual(completions.calls[0]["response_format"], {"type": "json_object"})
        self.assertTrue(
            any("not confirmed detections" in warning for warning in result["warnings"])
        )
        self.assertTrue(
            any("not validated for safety-critical use" in warning for warning in result["warnings"])
        )

    def test_schema_rejection_exposes_specific_validation_diagnostic(self):
        explanation = make_explanation([])
        response = make_response([])
        del response["warnings"]
        _, result, _ = self.interpret(
            explanation, [0.5], [7], response
        )
        self.assertEqual(result["fallback_reason"], "invalid_json_or_schema")
        self.assertEqual(result["response_error_type"], "ValueError")
        self.assertIn("missing or unexpected fields", result["response_error_message"])

    def test_truncated_response_exposes_finish_reason(self):
        explanation = make_explanation([])
        payload = build_prediction_payload(explanation, [0.5], [7])
        completions = FakeCompletions(content="", finish_reason="length")
        result = interpret_prediction_with_groq(
            payload,
            explanation,
            api_key=self.api_key,
            client=FakeClient(completions),
        )
        self.assertEqual(result["fallback_reason"], "invalid_json_or_schema")
        self.assertEqual(result["response_finish_reason"], "length")
        self.assertIn("token limit", result["response_error_message"])

    def test_response_diagnostic_redacts_credentials(self):
        explanation = make_explanation([])
        payload = build_prediction_payload(explanation, [0.5], [7])
        secret = "gsk_sensitive_example"
        completions = FakeCompletions(content=secret)
        result = interpret_prediction_with_groq(
            payload,
            explanation,
            api_key=secret,
            client=FakeClient(completions),
        )
        self.assertEqual(result["fallback_reason"], "invalid_json_or_schema")
        self.assertNotIn(secret, result["response_error_message"])

    def test_missing_api_key_uses_existing_deterministic_summary(self):
        explanation = make_explanation([])
        payload = build_prediction_payload(explanation, [0.5], [7])
        with patch("dotenv.load_dotenv"), patch.dict("os.environ", {}, clear=True):
            result = interpret_prediction_with_groq(payload, explanation)
        self.assertEqual(result["fallback_reason"], "missing_api_key")
        self.assertEqual(result["summary"], explanation["summary"])

    def test_sdk_client_configuration_uses_groq_endpoint_and_model_environment(self):
        explanation = make_explanation([])
        payload = build_prediction_payload(explanation, [0.5], [7])
        factory_calls = []
        completion_clients = []
        fake_module = ModuleType("groq")

        class FakeGroq:
            def __init__(self, **kwargs):
                factory_calls.append(kwargs)
                completions = FakeCompletions(make_response([]))
                completion_clients.append(completions)
                self.chat = SimpleNamespace(
                    completions=completions
                )
                self.base_url = kwargs["base_url"]

        fake_module.Groq = FakeGroq
        with patch.dict(sys.modules, {"groq": fake_module}), patch.dict(
            os.environ,
            {
                "GROQ_API_KEY": self.api_key,
                "GROQ_MODEL": "test/model",
                "GROQ_BASE_URL": "https://api.groq.com/openai/v1",
            },
            clear=True,
        ):
            result = interpret_prediction_with_groq(payload, explanation)

        self.assertEqual(result["source"], "groq")
        self.assertEqual(result["model"], "test/model")
        self.assertEqual(factory_calls[0]["base_url"], GROQ_BASE_URL)
        self.assertEqual(GROQ_BASE_URL, "https://api.groq.com")
        self.assertEqual(result["client_base_url"], "https://api.groq.com")
        self.assertNotIn("/openai/v1", result["client_base_url"])
        self.assertEqual(factory_calls[0]["timeout"], REQUEST_TIMEOUT_SECONDS)
        self.assertEqual(factory_calls[0]["max_retries"], 0)
        self.assertEqual(result["model"], "test/model")
        self.assertEqual(
            completion_clients[0].calls[0]["max_completion_tokens"],
            MAX_COMPLETION_TOKENS,
        )
        self.assertNotIn("reasoning_effort", completion_clients[0].calls[0])

    def test_llm_context_limits_to_top_eight_and_keeps_full_predictions(self):
        ids = list(range(10))
        gases = [
            {
                "component_id": component_id,
                "name": f"Gas_{component_id}",
                "probability": 0.11 + component_id * 0.01,
                "estimated_ppm": 10.0 + component_id,
            }
            for component_id in ids
        ]
        explanation = make_explanation(gases)
        thresholds = [0.1] * len(ids)
        expected_context_ids = list(range(9, 1, -1))
        response = make_response(expected_context_ids)
        payload = build_prediction_payload(explanation, thresholds, ids)
        completions = FakeCompletions(response)
        result = interpret_prediction_with_groq(
            payload,
            explanation,
            api_key=self.api_key,
            client=FakeClient(completions),
        )
        sent_context = json.loads(completions.calls[0]["messages"][1]["content"])

        self.assertEqual(len(payload["predictions"]), 10)
        self.assertEqual(len(payload["llm_context"]["predictions"]), MAX_LLM_CONTEXT_PREDICTIONS)
        self.assertEqual(
            [record["component_id"] for record in sent_context["predictions"]],
            expected_context_ids,
        )
        self.assertTrue(
            all(
                "presence_probability" in record and "selected_threshold" in record
                for record in sent_context["predictions"]
            )
        )
        self.assertEqual(sent_context["total_thresholded_prediction_count"], 10)
        self.assertEqual(sent_context["omitted_from_llm_context_count"], 2)
        self.assertNotIn("llm_context", sent_context)
        self.assertEqual(len(result["predicted_gases"]), 10)
        self.assertEqual(
            [record["estimated_concentration_ppm"] for record in result["predicted_gases"]],
            [10.0 + component_id for component_id in ids],
        )
        self.assertEqual(result["total_thresholded_prediction_count"], 10)
        self.assertEqual(result["omitted_from_llm_context_count"], 2)
        self.assertIn("subset of experimental", completions.calls[0]["messages"][0]["content"])

    def test_response_schema_requires_all_concise_output_fields(self):
        required = set(_RESPONSE_SCHEMA["required"])
        expected = {
            "mixture_summary",
            "warnings",
            "practical_recommendations",
            "uncertainty_disclaimer",
        }
        self.assertEqual(required, expected)
        self.assertTrue(_RESPONSE_SCHEMA["additionalProperties"] is False)
        self.assertEqual(set(_RESPONSE_SCHEMA["properties"]), required)
        self.assertNotIn("gas_observations", _RESPONSE_SCHEMA["properties"])
        response = make_response([])
        response["warnings"] = ["The supplied context is a subset."]
        validated = _validate_response(response)
        self.assertEqual(validated["warnings"], response["warnings"])

    def test_request_uses_json_object_mode_and_prompt_has_exact_contract(self):
        explanation = make_explanation([])
        _, _, completions = self.interpret(
            explanation, [0.5], [7], make_response()
        )
        request = completions.calls[0]
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertNotIn("json_schema", request["response_format"])
        system_prompt = request["messages"][0]["content"]
        for field in (
            "mixture_summary",
            "warnings",
            "practical_recommendations",
            "uncertainty_disclaimer",
        ):
            self.assertIn(field, system_prompt)
        self.assertIn("Do not omit, rename, or add keys", system_prompt)
        self.assertIn("no Markdown, code fences", system_prompt)
        self.assertIn('{"mixture_summary":', system_prompt)

    def test_parser_accepts_exact_simple_schema_output(self):
        response = make_response()
        self.assertEqual(set(response), set(_RESPONSE_SCHEMA["required"]))
        self.assertEqual(_validate_response(response), response)

    def test_response_validator_limits_warnings_and_recommendations_to_four(self):
        response = make_response([])
        response["warnings"] = ["Subset context does not show all outputs."] * 5
        with self.assertRaisesRegex(ValueError, "at most four"):
            _validate_response(response)
        response = make_response([])
        response["practical_recommendations"] = [
            "Verify with suitable calibrated equipment."
        ] * 5
        with self.assertRaisesRegex(ValueError, "at most four"):
            _validate_response(response)

    def test_safety_disclaimer_is_not_repeated_in_combined_uncertainty(self):
        response = make_response([])
        response["uncertainty_disclaimer"] = (
            "The model is not validated for safety-critical use."
        )
        _, result, _ = self.interpret(make_explanation([]), [0.5], [7], response)
        self.assertEqual(
            result["uncertainty_disclaimer"].count("not validated for"), 1
        )

    def test_timeout_uses_fallback(self):
        explanation = make_explanation([])
        payload = build_prediction_payload(explanation, [0.5], [7])
        client = FakeClient(FakeCompletions(error=TimeoutError("timeout")))
        result = interpret_prediction_with_groq(
            payload, explanation, api_key=self.api_key, client=client
        )
        self.assertEqual(result["fallback_reason"], "network_or_timeout_error")

    def test_rate_limit_fallback_includes_available_headers(self):
        explanation = make_explanation([])
        payload = build_prediction_payload(explanation, [0.5], [7])

        class RateLimitError(Exception):
            status_code = 429
            response = SimpleNamespace(
                headers={
                    "retry-after": "12",
                    "x-ratelimit-remaining-requests": "0",
                }
            )

        client = FakeClient(FakeCompletions(error=RateLimitError("limited")))
        result = interpret_prediction_with_groq(
            payload, explanation, api_key=self.api_key, client=client
        )
        self.assertEqual(result["fallback_reason"], "rate_limited")
        self.assertEqual(result["rate_limit"]["retry-after"], "12")
        self.assertEqual(result["rate_limit"]["x-ratelimit-remaining-requests"], "0")

    def test_provider_error_uses_fallback(self):
        explanation = make_explanation([])
        payload = build_prediction_payload(explanation, [0.5], [7])

        class ProviderError(Exception):
            status_code = 404

        secret = "gsk_test_sensitive_key"
        error = ProviderError(
            "model unavailable; headers={'Authorization': 'Bearer "
            + secret
            + "', 'x-api-key': '"
            + secret
            + "'}; key="
            + secret
        )
        client = FakeClient(FakeCompletions(error=error))
        result = interpret_prediction_with_groq(
            payload, explanation, api_key=secret, client=client
        )
        self.assertEqual(result["fallback_reason"], "provider_error")
        self.assertEqual(result["provider_error_type"], "ProviderError")
        self.assertIn("model unavailable", result["provider_error_message"])
        self.assertNotIn(secret, result["provider_error_message"])
        self.assertNotIn("Authorization", result["provider_error_message"])
        self.assertNotIn("x-api-key", result["provider_error_message"])
        self.assertEqual(result["summary"], explanation["summary"])

    def test_bad_request_extracts_failed_generation_and_request_configuration(self):
        explanation = make_explanation([])
        payload = build_prediction_payload(explanation, [0.5], [7])
        failed_generation = json.dumps(
            {
                "mixture_summary": "Cautious experimental summary.",
                "warnings": [],
                "practical_recommendations": [],
                "uncertainty_disclaimer": "Experimental interpretation only.",
            }
        )

        class BadRequestError(Exception):
            status_code = 400
            body = {
                "error": {
                    "code": "json_validate_failed",
                    "message": "Failed to generate JSON.",
                    "failed_generation": failed_generation,
                }
            }

        client = FakeClient(
            FakeCompletions(error=BadRequestError("unparsed exception body"))
        )
        result = interpret_prediction_with_groq(
            payload,
            explanation,
            api_key=self.api_key,
            client=client,
        )

        self.assertEqual(result["fallback_reason"], "provider_error")
        self.assertEqual(result["provider_error_code"], "json_validate_failed")
        self.assertEqual(result["failed_generation_length"], len(failed_generation))
        self.assertEqual(result["failed_generation_tail"], failed_generation[-1200:])
        self.assertTrue(result["failed_generation_json_parseable"])
        self.assertIsNone(result["failed_generation_json_error"])
        self.assertEqual(
            set(result["failed_generation_keys"]),
            {
                "mixture_summary",
                "warnings",
                "practical_recommendations",
                "uncertainty_disclaimer",
            },
        )
        self.assertEqual(result["failed_generation_schema_errors"], [])
        self.assertEqual(result["request_model"], DEFAULT_GROQ_MODEL)
        self.assertEqual(result["request_max_completion_tokens"], 4096)
        self.assertEqual(result["request_reasoning_effort"], "none")
        self.assertEqual(result["request_response_format_type"], "json_object")
        self.assertIsNone(result["request_json_schema_strict"])
        self.assertEqual(result["provider_error_message"], "Failed to generate JSON.")
        self.assertEqual(result["summary"], explanation["summary"])

    def test_malformed_truncated_failed_generation_is_bounded_and_sanitized(self):
        explanation = make_explanation([])
        payload = build_prediction_payload(explanation, [0.5], [7])
        secret = "gsk_sensitive_example"
        bearer_token = "otherBearerToken_234"
        failed_generation = (
            '{"mixture_summary":"partial","warnings":['
            + ("x" * 1400)
            + f" Bearer {bearer_token}"
        )

        class BadRequestError(Exception):
            status_code = 400
            body = {
                "error": {
                    "code": "json_validate_failed",
                    "message": "Failed to generate JSON.",
                    "failed_generation": failed_generation,
                }
            }

        result = interpret_prediction_with_groq(
            payload,
            explanation,
            api_key=secret,
            client=FakeClient(FakeCompletions(error=BadRequestError())),
        )

        self.assertFalse(result["failed_generation_json_parseable"])
        self.assertIsInstance(result["failed_generation_json_error"], str)
        self.assertEqual(result["failed_generation_length"], len(failed_generation))
        self.assertLessEqual(len(result["failed_generation_tail"]), 1200)
        self.assertNotIn(secret, result["failed_generation_tail"])
        self.assertNotIn(bearer_token, result["failed_generation_tail"])
        self.assertEqual(result["failed_generation_keys"], [])
        self.assertEqual(result["failed_generation_schema_errors"], [])

    def test_parseable_failed_generation_reports_schema_errors(self):
        explanation = make_explanation([])
        payload = build_prediction_payload(explanation, [0.5], [7])
        failed_generation = json.dumps(
            {
                "mixture_summary": "Summary.",
                "warnings": [1],
                "recommend": "extra field",
            }
        )

        class BadRequestError(Exception):
            status_code = 400
            body = {
                "error": {
                    "code": "json_validate_failed",
                    "failed_generation": failed_generation,
                }
            }

        result = interpret_prediction_with_groq(
            payload,
            explanation,
            api_key=self.api_key,
            client=FakeClient(FakeCompletions(error=BadRequestError())),
        )

        self.assertTrue(result["failed_generation_json_parseable"])
        self.assertEqual(
            result["failed_generation_schema_errors"],
            [
                "missing key: practical_recommendations",
                "missing key: uncertainty_disclaimer",
                "unexpected key: recommend",
                "incorrect value type: warnings items must be strings",
            ],
        )

    def test_selected_threshold_is_verified_before_sending(self):
        explanation = make_explanation(
            [{"component_id": 7, "name": "CarbonDioxide_CO2", "probability": 0.4}]
        )
        with self.assertRaisesRegex(ValueError, "not above its selected threshold"):
            build_prediction_payload(explanation, [0.5], [7])


if __name__ == "__main__":
    unittest.main()
