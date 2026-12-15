"""Request and response models of the promptops-lab API."""

from typing import Literal

from pydantic import BaseModel, Field


class PromptVersion(BaseModel):
    version: str
    name: str
    description: str = ""
    input_variables: list[str] = ["context", "question"]
    template: str
    # builtin: shipped in the package. saved: made through POST /prompts.
    source: Literal["builtin", "saved"] = "builtin"


class NewPromptRequest(BaseModel):
    template: str
    description: str = ""


class EvaluationRequest(BaseModel):
    prompt_version: str
    # Optional -- when omitted, the stored template of prompt_version is
    # used. When provided, this raw template is used instead, under the
    # given prompt_version label (an unsaved edit in the UI).
    custom_template: str | None = None
    # A model name of the gateway; default OLLAMA_DEFAULT_MODEL.
    model: str | None = None


class RunRequest(BaseModel):
    """One sandbox call: a stored version or an unsaved template."""

    version: str | None = None
    template: str | None = None
    context: str
    question: str
    model: str | None = None
    repeats: int = Field(default=1, ge=1, le=5)


class RunResult(BaseModel):
    outputs: list[str]
    # How many outputs are the same as the first one (determinism).
    identical: int
    latency_p50_s: float
    model: str


class DiffLine(BaseModel):
    op: Literal[" ", "-", "+"]
    text: str


class PromptDiff(BaseModel):
    base: str
    head: str
    lines: list[DiffLine]


class LeaderboardRow(BaseModel):
    prompt_version: str
    model: str
    avg_faithfulness: float
    avg_relevance: float
    avg_hallucination: float
    hallucination_ci_lower: float
    hallucination_ci_upper: float
    determinism_rate: float
    determinism_rate_ci_lower: float
    determinism_rate_ci_upper: float
    latency_p95_seconds: float
    n: int
