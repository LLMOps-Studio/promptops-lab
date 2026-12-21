<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo-dark.svg">
    <img alt="Evenbeam" src="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo.svg" height="72">
  </picture>
</p>

# evenbeam-prompts

> Part of **[Evenbeam](https://github.com/evenbeam/evenbeam)**: open-source platform to build, evaluate and safely ship LLM agents.

_Formerly promptops-lab._

![Status](https://img.shields.io/badge/Status-Active-success)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Stack](https://img.shields.io/badge/Stack-DeepEval_%7C_MLflow_%7C_Ollama-purple)

> Standalone laboratory for A/B regression-testing prompt versions against a local LLM.

## Problem & Goal

Prompt changes are easy to make and easy to silently regress — a rewording meant to fix one failure case can quietly hurt faithfulness or relevance on others. PromptOps Lab turns "does this new prompt actually help?" into a repeatable, scored comparison instead of a gut check: run a fixed evaluation dataset against a named prompt version, get faithfulness/relevance/hallucination scores back, and compare versions over time via MLflow.

## Architecture

```mermaid
flowchart LR
    Req["POST /evaluate<br/>{prompt_version}"] --> Pipeline["PromptEvaluatorPipeline<br/>.evaluate_version()"]
    Pipeline --> Dataset[("evaluation dataset<br/>context + question pairs")]
    Pipeline --> Agent["prompt-versioned agent<br/>(v1 zero-shot / v2 few-shot)"]
    Agent --> LLM[("Ollama")]
    Pipeline --> Eval["LLMEvaluator<br/>faithfulness + relevance"]
    Pipeline --> Hallucination["DeepEval<br/>HallucinationMetric"]
    Pipeline --> Result["avg_metrics<br/>(+ context/response contract fields)"]
    Result -.->|log_metrics per step| MLflow[("📈 MLflow")]
```

Each dataset item is scored individually and logged to MLflow as a step within a single run (`eval_{prompt_version}`), so you can see per-item variance, not just the aggregate.

## Concrete Metrics (example run, `phi3:latest`)

| Metric | v1 (zero-shot) | v2 (few-shot) |
|---|---|---|
| Avg. Faithfulness | reported per run via `/evaluate` | reported per run via `/evaluate` |
| Avg. Relevance | reported per run via `/evaluate` | reported per run via `/evaluate` |
| Avg. Hallucination | reported per run via `/evaluate` | reported per run via `/evaluate` |

> Numbers are dataset- and model-dependent by design — run `/evaluate` for both versions and diff the MLflow runs rather than trusting static numbers in a README.

## Extension Points

- **LLM Provider**: switch from local Ollama to a cloud endpoint via `evenbeam_sdk.client.factory.get_llm_client` (`BaseLLMClient` contract).
- **New prompt versions**: add a new version string + corresponding prompt template to the agent; `PromptEvaluatorPipeline.evaluate_version()` is version-agnostic.
- **New evaluation dataset**: swap `load_dataset()`'s source file for a domain-specific set of `{context, question}` pairs.

## Setup

```bash
# via the shared platform infra
cd ../evenbeam-platform && docker compose up -d ollama mlflow

cd ../evenbeam-prompts
python -m venv .venv && source .venv/bin/activate  # .venv\Scripts\activate on Windows
pip install -e .
uvicorn promptops_lab.api:app --reload --port 8003
```

Or via the full stack (`docker compose up --build` from `evenbeam-platform`), and interact through the **PromptOps Lab** tab in the [Studio UI](../evenbeam-ui).

## License

Evenbeam is licensed under the Apache License 2.0. Versions released before 2026-12-21 were published under the MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
