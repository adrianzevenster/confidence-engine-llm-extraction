# Token-Level Confidence Engine for LLM Extraction

Open-source-first reference implementation for LLM extraction confidence.

It captures token-level log probabilities, computes token/span/field confidence, detects likely hallucinated spans, supports JSON-schema constrained decoding, calibrates confidence against labels, and exposes inference-time routing decisions.

## What this gives you

- vLLM OpenAI-compatible adapter with `logprobs`
- Hugging Face local adapter with token scores
- Token metrics: probability, entropy, margin, surprise, entropy spike
- Span and field aggregation for JSON extraction
- Semantic consistency scoring through multi-sample agreement
- Calibration pipeline with temperature scaling and isotonic regression
- Fallback routing: accept, retry, retrieve, switch model, or human-review
- FastAPI inference API
- Kafka consumer skeleton
- ClickHouse analytics writer
- OpenTelemetry tracing
- Docker Compose for API, Kafka, ClickHouse, and vLLM endpoint placeholder
- Tests for scoring and routing

## Recommended model path

Start with vLLM and an open-weight instruct model such as:

- `Qwen/Qwen3-8B` or a larger Qwen3 instruct variant where your infra allows it
- `mistralai/Mistral-Small-3.1-24B-Instruct-2503`
- `meta-llama/Llama-3.3-70B-Instruct` where license and GPU budget allow it

For production-style DVS extraction, prefer vLLM over direct Hugging Face generation because you get serving, batching, OpenAI-compatible APIs, and better operational behavior.

## Run locally

```bash
cp .env.example .env
docker compose up -d clickhouse redpanda
uvicorn confidence_engine.api.main:app --reload --host 0.0.0.0 --port 8080
```

Run with a vLLM server:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-8B \
  --served-model-name qwen3-8b \
  --enable-auto-tool-choice
```

Then:

```bash
curl -X POST http://localhost:8080/v1/extract \
  -H 'content-type: application/json' \
  -d @examples/request.financial_report.json
```

## Calibration

Add labelled extraction examples:

```bash
python scripts/calibrate.py --input data/calibration_examples.jsonl --output artifacts/calibrator.joblib
```

Each JSONL row:

```json
{
  "features": {"mean_logprob": -0.42, "mean_entropy": 0.31, "schema_valid": 1},
  "label": 1
}
```

## Design principle

Do not use one confidence number as truth. Use confidence as an abstention/routing signal and calibrate it against real downstream extraction correctness.
