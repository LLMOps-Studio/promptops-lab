from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from promptops_lab import api
from promptops_lab.evaluation.leaderboard import Leaderboard
from promptops_lab.prompts.store import PromptStore

TEMPLATE = "Answer from the context.\nContext: {context}\nQuestion: {question}"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "store", PromptStore(saved_dir=tmp_path))
    monkeypatch.setattr(api, "leaderboard", Leaderboard())
    return TestClient(api.app)


def test_lists_the_builtin_versions(client):
    versions = client.get("/prompts").json()
    assert [v["version"] for v in versions][:2] == ["v1", "v2"]
    assert {v["source"] for v in versions} == {"builtin"}


def test_save_makes_the_next_version_and_never_overwrites(client):
    first = client.post("/prompts", json={"template": TEMPLATE}).json()
    second = client.post("/prompts", json={"template": TEMPLATE + "\n"}).json()
    assert (first["version"], second["version"]) == ("v3", "v4")
    assert client.get("/prompts/v3").json()["template"] == TEMPLATE


def test_save_refuses_a_template_without_placeholders(client):
    response = client.post("/prompts", json={"template": "Context: {context}"})
    assert response.status_code == 422
    assert "{question}" in response.json()["detail"]


def test_diff_marks_added_and_removed_lines(client):
    client.post("/prompts", json={"template": TEMPLATE})
    diff = client.get("/diff", params={"base": "v1", "head": "v3"}).json()
    ops = {line["op"] for line in diff["lines"]}
    assert {"-", "+"} <= ops
    assert client.get("/diff", params={"base": "v1", "head": "v9"}).status_code == 404


@patch("promptops_lab.agents.support_agent.get_llm_client")
def test_run_repeats_and_counts_identical_outputs(mock_client, client):
    mock_client.return_value.generate.side_effect = ["No.", "No.", "Yes."]
    result = client.post(
        "/run",
        json={
            "version": "v1",
            "context": "c",
            "question": "q",
            "model": "m",
            "repeats": 3,
        },
    ).json()
    assert result["outputs"] == ["No.", "No.", "Yes."]
    assert (result["identical"], result["model"]) == (2, "m")
    assert mock_client.return_value.generate.call_args.kwargs["model"] == "m"


def test_run_needs_exactly_one_of_version_and_template(client):
    body = {"context": "c", "question": "q"}
    assert client.post("/run", json=body).status_code == 422
    both = {**body, "version": "v1", "template": TEMPLATE}
    assert client.post("/run", json=both).status_code == 422


@patch("promptops_lab.api.PromptEvaluatorPipeline")
def test_evaluation_goes_to_the_leaderboard(mock_pipeline, client):
    metrics = {
        "avg_faithfulness": 0.9,
        "avg_relevance": 0.8,
        "avg_hallucination": 0.1,
        "hallucination_ci_lower": 0.02,
        "hallucination_ci_upper": 0.4,
        "determinism_rate": 1.0,
        "determinism_rate_ci_lower": 0.57,
        "determinism_rate_ci_upper": 1.0,
        "latency_p95_seconds": 1.2,
    }
    mock_pipeline.return_value.evaluate_version.return_value = metrics
    mock_pipeline.return_value.load_dataset.return_value = [{}, {}, {}]

    response = client.post("/evaluate", json={"prompt_version": "v2", "model": "m"})

    assert response.status_code == 200
    mock_pipeline.assert_called_once_with(model="m")
    rows = client.get("/leaderboard").json()
    assert rows == [{"prompt_version": "v2", "model": "m", "n": 3, **metrics}]


class TestHallucinationJudge:
    def judge(self, answer):
        from unittest.mock import MagicMock

        from promptops_lab.evaluation.hallucination import HallucinationJudge

        client = MagicMock()
        client.generate.return_value = answer
        return HallucinationJudge(client, model="m"), client

    def test_reads_a_yes_or_no_verdict(self):
        assert self.judge("Yes.")[0].hallucinates("c", "a")
        assert not self.judge("no, it is supported")[0].hallucinates("c", "a")

    def test_an_unclear_verdict_counts_as_a_hallucination(self):
        judge, client = self.judge("It depends.")
        assert judge.hallucinates("c", "a")
        assert client.generate.call_args.kwargs["model"] == "m"
