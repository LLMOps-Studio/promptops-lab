<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo-dark.svg">
    <img alt="Evenbeam" src="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo.svg" height="48">
  </picture>
</p>

# evenbeam-prompts

> Part of **[Evenbeam](https://github.com/evenbeam/evenbeam)**: open-source platform to build, evaluate and safely ship LLM agents.

_Formerly LLMOps Studio._

**Compares prompt versions on one model: a sandbox, a line diff, an evaluation on a golden set and a leaderboard.**

> This README uses ASD-STE100 Simplified Technical English.

## API

| Method and path | Function |
|---|---|
| `GET /prompts`, `GET /prompts/{version}` | The prompt versions (built-in `v1` zero-shot and `v2` few-shot) and the template of one version. |
| `POST /run` | The sandbox: a version or an unsaved template on one context and question. `repeats` > 1 shows how many outputs are the same (determinism). |
| `GET /diff?base=&head=` | Line diff of two versions. |
| `POST /evaluate` | Runs the golden set with one version and one model. Gives faithfulness, relevance and hallucination scores. The result goes to MLflow (one step for each item) and to the leaderboard. |
| `GET /leaderboard` | The latest evaluation of each version and model. |
| `GET /health` | Liveness. |

The scores come from an LLM judge (`evenbeam-sdk`) and DeepEval. They depend on the model and the dataset: compare two versions on the same model, not a number from this README.

## In Evenbeam

The Prompt page of evenbeam-ui has the sandbox, the diff and the leaderboard. The Workflow Studio nodes are `prompt_run` and `prompt_evaluate`.

## Run alone

```bash
pip install -e ".[dev]"
export OLLAMA_HOST=http://localhost:8080 LLM_API_KEY=<gateway key>
uvicorn promptops_lab.api:app --reload --port 8003
```

All model calls go through [evenbeam-gateway](https://github.com/evenbeam/evenbeam-gateway). In the platform stack, the compose profile `lab-prompt` starts the lab (`make up STACK="core ollama lab-prompt"`). The API docs are at `http://localhost:8003/docs`.

## Tests

```bash
pytest -q
```

The tests use fakes for the model and the stores. They need no GPU and no model server.

## License

Evenbeam is licensed under the Apache License 2.0. Versions released before 2026-12-21 were published under the MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
