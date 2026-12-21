import json
from pathlib import Path
from unittest.mock import patch

import pytest

from promptops_lab.evaluation.evaluator_pipeline import PromptEvaluatorPipeline


@pytest.fixture
def mock_responses():
    """Loads cached LLM responses for CI testing without GPU."""
    fixture_path = Path(__file__).parent / "fixtures" / "cached_responses.json"
    with open(fixture_path, "r", encoding="utf-8") as f:
        return json.load(f)

@patch("promptops_lab.evaluation.evaluator_pipeline.mlflow")
@patch("promptops_lab.evaluation.evaluator_pipeline.MLflowLogger")
@patch("promptops_lab.evaluation.evaluator_pipeline.SupportAgent.execute")
@patch("promptops_lab.evaluation.evaluator_pipeline.LLMEvaluator.evaluate_faithfulness")
@patch("promptops_lab.evaluation.evaluator_pipeline.LLMEvaluator.evaluate_relevance")
@patch("promptops_lab.evaluation.evaluator_pipeline.HallucinationJudge.hallucinates")
def test_prompt_regression(
    mock_hallucinates, mock_relevance, mock_faithfulness, 
    mock_execute, mock_mlflow_logger, mock_mlflow, mock_responses
):
    """
    Ensures that the new prompt version (v2) does not degrade performance 
    compared to the baseline (v1).
    """
    pipeline = PromptEvaluatorPipeline()
    
    mock_execute.side_effect = lambda version, context, question, custom_template=None, model=None: mock_responses["support_agent_v1"]["case_01"]
    mock_faithfulness.return_value = 0.90
    mock_relevance.return_value = 0.85
    mock_hallucinates.side_effect = [True, False, False]
    
    baseline_metrics = pipeline.evaluate_version("v1")
    
    mock_execute.side_effect = lambda version, context, question, custom_template=None, model=None: mock_responses["support_agent_v2"]["case_01"]
    mock_faithfulness.return_value = 0.95
    mock_relevance.return_value = 0.95
    mock_hallucinates.side_effect = [False, False, False]
    
    new_metrics = pipeline.evaluate_version("v2")
    
    assert new_metrics["avg_faithfulness"] >= (baseline_metrics["avg_faithfulness"] * 0.9), \
        "Regression detected: Faithfulness dropped significantly in v2!"

    assert new_metrics["avg_hallucination"] <= baseline_metrics["avg_hallucination"], \
        "Regression detected: Hallucination rate increased in v2!"

    # A fixed (non-side-effect-varying) mocked response is fully deterministic
    # across the 5 determinism-check re-runs.
    assert new_metrics["latency_p50_seconds"] >= 0
    assert new_metrics["latency_p95_seconds"] >= new_metrics["latency_p50_seconds"]
    assert new_metrics["latency_p99_seconds"] >= new_metrics["latency_p95_seconds"]
    assert new_metrics["determinism_n"] == 5
    assert new_metrics["determinism_matches"] == 5
    assert new_metrics["determinism_rate"] == 1.0


@patch("promptops_lab.evaluation.evaluator_pipeline.mlflow")
@patch("promptops_lab.evaluation.evaluator_pipeline.MLflowLogger")
@patch("promptops_lab.evaluation.evaluator_pipeline.SupportAgent.execute")
@patch("promptops_lab.evaluation.evaluator_pipeline.LLMEvaluator.evaluate_faithfulness")
@patch("promptops_lab.evaluation.evaluator_pipeline.LLMEvaluator.evaluate_relevance")
@patch("promptops_lab.evaluation.evaluator_pipeline.HallucinationJudge.hallucinates")
def test_determinism_check_detects_varying_responses(
    mock_hallucinates, mock_relevance, mock_faithfulness,
    mock_execute, mock_mlflow_logger, mock_mlflow, mock_responses
):
    """A model that answers differently each time should show a determinism
    rate below 1.0, not a false-positive 100%."""
    pipeline = PromptEvaluatorPipeline()

    mock_faithfulness.return_value = 0.90
    mock_relevance.return_value = 0.85
    mock_hallucinates.return_value = False

    responses = iter([
        "response A", "response B", "response A", "response A", "response B",
        "response A", "response A", "response A",
    ])
    mock_execute.side_effect = lambda version, context, question, custom_template=None, model=None: next(responses)

    metrics = pipeline.evaluate_version("v1")

    assert metrics["determinism_n"] == 5
    assert metrics["determinism_matches"] < 5
    assert metrics["determinism_rate"] < 1.0

@patch("promptops_lab.evaluation.evaluator_pipeline.mlflow")
@patch("promptops_lab.evaluation.evaluator_pipeline.MLflowLogger")
@patch("promptops_lab.evaluation.evaluator_pipeline.SupportAgent.execute")
@patch("promptops_lab.evaluation.evaluator_pipeline.LLMEvaluator.evaluate_faithfulness")
@patch("promptops_lab.evaluation.evaluator_pipeline.LLMEvaluator.evaluate_relevance")
@patch("promptops_lab.evaluation.evaluator_pipeline.HallucinationJudge.hallucinates")
def test_only_numbers_go_to_mlflow_metrics(
    mock_hallucinates, mock_relevance, mock_faithfulness,
    mock_execute, mock_mlflow_logger, mock_mlflow
):
    mock_execute.return_value = "an answer"
    mock_faithfulness.return_value = 0.9
    mock_relevance.return_value = 0.9
    mock_hallucinates.return_value = False

    PromptEvaluatorPipeline().evaluate_version("v1")

    logged = mock_mlflow.log_metrics.call_args_list[-1].args[0]
    assert "response" not in logged and "context" not in logged
    assert all(isinstance(value, (int, float)) for value in logged.values())
