# Groq interpretation of downstream predictions

## Architecture and data flow

The downstream inference pipeline remains unchanged. It produces per-spectrum
presence probabilities, applies its validation-selected thresholds, and
generates ppm estimates only for detected gases with an available regression
estimate. `scripts/groq_interpretation.py` accepts that already-thresholded
output and packages only detected component IDs/names, probabilities,
corresponding selected thresholds, ppm estimates (or an explicit unavailable
reason), and fixed performance limitations. Raw spectra, labels, and test
targets are never sent.

The client makes one Groq request per explicit analysis, using the official
`groq` Python SDK with the API origin `https://api.groq.com` (the SDK appends
`/openai/v1` to the request path). It uses Groq JSON Object Mode rather than
strict JSON Schema Mode because strict mode repeatedly returned malformed
output for this response contract. The prompt requires one JSON object with
exactly `mixture_summary`, `warnings`, `practical_recommendations`, and
`uncertainty_disclaimer`. The response is parsed with `json.loads()` and
validated locally for exact keys, value types, non-empty required strings,
content limits, and safety rules before it can be displayed.
All generated text must remain qualitative: the model must not repeat or
reinterpret counts, percentages, probabilities, thresholds, ratios,
concentrations, ppm levels, or numeric ranges. Chemical formulas such as CO2,
H2S, and C2H6 are permitted as gas labels. Numerical results, including the
total and omitted prediction counts, are calculated and displayed separately
by the application; original prediction values remain intact in application
output.
The LLM `warnings` field is required to be empty. Its mixture summary is
restricted to neutral descriptions of represented chemical families; the
application, not the LLM, supplies all safety warnings and disclaimers. If a
summary is rejected, the fallback diagnostics include the sanitized rejected
summary (up to 500 characters) and the specific matched safety phrase.
The origin is explicitly pinned so a stale `GROQ_BASE_URL` environment setting
cannot duplicate the API path. The demo prints the effective client base URL
without exposing credentials. Numerical predictions are separately preserved from
the original pipeline output. A deterministic safety layer adds required
warnings and cautious verification recommendations; it does not rely on the
LLM for safety decisions.

The default model is `qwen/qwen3.8-27b`, requested with
`reasoning_effort="none"`. Requests use a `max_completion_tokens` budget of
4096. At most the eight predictions
with the largest probability-to-validation-threshold ratio are included in
the LLM context; that context also states the total thresholded predictions
and how many were omitted. The returned application object retains every
original thresholded prediction and concentration. The local response
contract contains only `mixture_summary`, `warnings`,
`practical_recommendations`, and `uncertainty_disclaimer`; per-prediction
observations remain deterministic application output rather than nested
LLM-generated objects. Concise warning/recommendation list limits are enforced
during local validation.

If credentials, the SDK, the model/provider, the network, or a valid response
are unavailable, the current deterministic `explain_prediction()` output is
returned with explicit fallback status. HTTP 429 responses are not retried;
available request/token rate-limit and retry headers are returned to the user.
Imports and tests do not create a client or make network requests.
Invalid JSON/schema fallbacks include a sanitized response error type/message
and completion finish reason when available; the demo prints these diagnostics
without dumping response content or credentials. Provider errors also expose
the provider error code, bounded sanitized failed-generation tail and length,
JSON parse/schema diagnostics, and the effective request configuration. The
prompt and prediction payload are not included in these diagnostics.

## GroqCloud setup

1. Create a GroqCloud account at [console.groq.com](https://console.groq.com/)
   and create an API key from the API Keys page. The free tier may support
   occasional manual demonstrations, subject to current model availability and
   quotas; no paid OpenAI account or local inference runtime is used.
2. Select the project's existing `dlclass` Anaconda environment in VS Code,
   then install the optional dependencies:

   ```powershell
   conda activate dlclass
   python -m pip install -r requirements-llm.txt
   ```

3. Copy `.env.example` to `.env`, replace the placeholder with your key, and
   keep the file private. `.env` and other `.env.*` files are ignored by Git;
   `.env.example` contains placeholders only. The client loads `.env` when an
   interpretation is requested. Alternatively, set `GROQ_API_KEY` directly
   in the process environment.
4. `GROQ_MODEL` optionally selects a model. Its default is
   `qwen/qwen3.8-27b`. Set `GROQ_MODEL=qwen/qwen3.8-27b` in `.env` to select
   it explicitly. Model availability can change; an unavailable model
   results in the deterministic fallback rather than a second API call.

## Manual demonstration

The script reads one row from the existing saved downstream prediction shard
and uses its validation-selected thresholds. It does not load spectra, rerun
model inference, alter experiment outputs, or train anything:

```powershell
python -m scripts.groq_interpretation_demo --row-index 0
```

Use `--find-predicted-row` to search the existing prediction manifest for the
first spectrum with at least one thresholded prediction. Use `--run-dir` to
select another saved M3 result directory. This script makes at most one real
request, and only when `GROQ_API_KEY` is configured. Without a key or available
service it prints the deterministic fallback and reason.

In `notebooks/03_downstream_gas_identification.ipynb`, run the existing
prediction/explanation cells first, then the final **Optional Groq
interpretation** cell. Set `ENABLE_GROQ_INTERPRETATION = True` in that cell to
request one analysis of the first saved example. It is disabled by default.
Do not use Run All to launch training merely to access the LLM layer; the
standalone script can use existing saved artifacts.

## Free-tier limits and failure behavior

Groq free-tier request/token quotas, per-model limits, and model availability
are controlled by Groq and may change. Check the current limits in the Groq
console and official documentation before a demonstration. The client performs
one request per requested interpretation, uses a 20-second timeout, disables
automatic retries, caps response length, and surfaces rate-limit headers when
available. A 429, timeout, network failure, provider/model error, missing key,
missing SDK, invalid JSON, or schema mismatch returns the deterministic
explanation without disrupting the downstream application.

## Interpretation and safety limitations

The current detector's saved test results show macro-F1 0.1179, micro-F1
0.1212, precision 0.0677, and recall 0.5772. False-positive predictions are
common. Every predicted gas must therefore be described as an experimental
model output, never a confirmed detection. Regression values are model
estimates and are not calibrated safety measurements.

The layer does not claim that an environment is safe when no supported gas is
predicted, infer odors, invent exposure limits or health effects, or modify
probabilities/concentrations. CO2-related predictions can trigger only the
cautious recommendation to check ventilation and verify an elevated reading
with calibrated equipment. For potentially hazardous concerns, follow
applicable site procedures and use suitable calibrated detection equipment.
This model and explanation layer are not validated for safety-critical use.
