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
`groq` Python SDK, the OpenAI-compatible Groq API base URL, strict JSON-schema
output, and an additional local schema/business-rule validation before the
result can be displayed. Numerical predictions are separately preserved from
the original pipeline output. A deterministic safety layer adds required
warnings and cautious verification recommendations; it does not rely on the
LLM for safety decisions.

If credentials, the SDK, the model/provider, the network, or a valid response
are unavailable, the current deterministic `explain_prediction()` output is
returned with explicit fallback status. HTTP 429 responses are not retried;
available request/token rate-limit and retry headers are returned to the user.
Imports and tests do not create a client or make network requests.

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
   `qwen/qwen3.8-27b`. Model availability can change; an unavailable model
   results in the deterministic fallback rather than a second API call.

## Manual demonstration

The script reads one row from the existing saved downstream prediction shard
and uses its validation-selected thresholds. It does not load spectra, rerun
model inference, alter experiment outputs, or train anything:

```powershell
python -m scripts.groq_interpretation_demo --row-index 0
```

Use `--run-dir` to select another saved M3 result directory. This script makes
at most one real request, and only when `GROQ_API_KEY` is configured. Without a
key or available service it prints the deterministic fallback and reason.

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
