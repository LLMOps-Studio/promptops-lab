import os
import statistics
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from llmops_common.config.settings import settings
from llmops_common.observability.instrumentation import instrument_app

from promptops_lab.agents.support_agent import SupportAgent
from promptops_lab.errors import InvalidTemplateError, PromptNotFoundError
from promptops_lab.evaluation.evaluator_pipeline import PromptEvaluatorPipeline
from promptops_lab.evaluation.leaderboard import Leaderboard
from promptops_lab.models import (
    EvaluationRequest,
    LeaderboardRow,
    NewPromptRequest,
    PromptDiff,
    PromptVersion,
    RunRequest,
    RunResult,
)
from promptops_lab.prompts.diff import PromptDiffer
from promptops_lab.prompts.store import PromptStore

app = FastAPI(
    title="PromptOps Lab API",
    description="LLMOps laboratory for prompt versioning and evaluation.",
    version="0.1.0",
)
instrument_app(app)

# Enable CORS for the Vite frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "CORS_ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000"
    ).split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

store = PromptStore()
leaderboard = Leaderboard()


@app.get("/health")
def health_check():
    """Confirms the laboratory API is up and running."""
    return {"status": "healthy", "service": "promptops-lab"}


@app.get("/prompts", summary="List the prompt versions")
def list_prompts() -> list[PromptVersion]:
    """Built-in versions (v1, v2) and versions saved through POST /prompts."""
    return store.versions()


@app.get("/prompts/{version}", summary="Fetch an existing prompt template for editing")
def get_prompt_template(version: str) -> PromptVersion:
    """Returns the template of a version, so the UI can load it into an
    editable text area before it runs a changed copy."""
    try:
        return store.get(version)
    except PromptNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/prompts", status_code=201, summary="Save a template as a new version")
def save_prompt(request: NewPromptRequest) -> PromptVersion:
    """A saved version never changes; each save makes the next version."""
    try:
        return store.save(request.template, request.description)
    except InvalidTemplateError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/run", summary="Run one prompt once or several times")
def run_prompt(request: RunRequest) -> RunResult:
    """The sandbox: a stored version or an unsaved template, on one context
    and question. With repeats > 1 the result shows how many outputs match."""
    if (request.version is None) == (request.template is None):
        raise HTTPException(
            status_code=422, detail="Send version or template, not both."
        )
    agent = SupportAgent(store=store)
    outputs, latencies = [], []
    try:
        for _ in range(request.repeats):
            started = time.perf_counter()
            outputs.append(
                agent.execute(
                    version=request.version or "custom",
                    context=request.context,
                    question=request.question,
                    custom_template=request.template,
                    model=request.model,
                )
            )
            latencies.append(time.perf_counter() - started)
    except PromptNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except KeyError as e:
        raise HTTPException(
            status_code=422, detail=f"Unknown placeholder in the template: {e}"
        )
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Run failed: {e!s}")
    return RunResult(
        outputs=outputs,
        identical=sum(output == outputs[0] for output in outputs),
        latency_p50_s=round(statistics.median(latencies), 3),
        model=request.model or settings.OLLAMA_DEFAULT_MODEL,
    )


@app.get("/diff", summary="Line diff of two prompt versions")
def diff_prompts(base: str, head: str) -> PromptDiff:
    try:
        return PromptDiffer.diff(
            store.get(base).template, store.get(head).template, base, head
        )
    except PromptNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/evaluate", summary="Evaluate a specific prompt version")
def evaluate_prompt(request: EvaluationRequest) -> dict[str, Any]:
    """Runs the golden dataset through one prompt version and one model. The
    result goes to MLflow and to the leaderboard."""
    try:
        pipeline = PromptEvaluatorPipeline(model=request.model)
        results = pipeline.evaluate_version(
            prompt_version=request.prompt_version,
            custom_template=request.custom_template,
        )
    except PromptNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {e!s}")
    model = request.model or settings.OLLAMA_DEFAULT_MODEL
    leaderboard.record(
        request.prompt_version, model, results, n=len(pipeline.load_dataset())
    )
    return {
        "status": "success",
        "prompt_version": request.prompt_version,
        "model": model,
        "results": results,
    }


@app.get("/leaderboard", summary="Latest evaluation of each version and model")
def get_leaderboard() -> list[LeaderboardRow]:
    return leaderboard.rows()
