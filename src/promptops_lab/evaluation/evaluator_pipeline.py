import json
import time
import mlflow
from pathlib import Path
from typing import Dict, Optional

# Importing from the shared platform SDK
from llmops_common.eval.evaluator import LLMEvaluator
from llmops_common.logging.mlflow_logger import MLflowLogger
from llmops_common.client.factory import get_llm_client
from llmops_common.stats.proportions import WilsonScore

from promptops_lab.agents.support_agent import SupportAgent
from promptops_lab.evaluation.hallucination import HallucinationJudge
from promptops_lab.evaluation.latency import compute_latency_stats

class PromptEvaluatorPipeline:
    # Packaged with the module, so an installed lab (pip, container) has it.
    DEFAULT_DATASET = Path(__file__).parent / "data" / "golden_dataset.json"

    def __init__(self, dataset_path: Path = None, model: Optional[str] = None):
        if dataset_path is None:
            self.dataset_path = self.DEFAULT_DATASET
        else:
            self.dataset_path = Path(dataset_path)
            
        self.agent = SupportAgent()
        # The model under test; None means the client's default model.
        self.model = model
        
        llm_client = get_llm_client()
        self.llm_evaluator = LLMEvaluator(client=llm_client)
        self.mlflow_logger = MLflowLogger(experiment_name="promptops")
        self.hallucination_judge = HallucinationJudge(client=llm_client)

    def load_dataset(self) -> list:
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Golden dataset not found at: {self.dataset_path}")

        with open(self.dataset_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _check_determinism(
        self,
        prompt_version: str,
        context: str,
        question: str,
        custom_template: Optional[str],
        n: int = 5,
    ) -> Dict[str, float]:
        """
        Re-runs the same prompt/context/question `n` times and measures how
        often the response comes back identical -- a check on how
        deterministic the model's output actually is in practice.

        Run once per evaluate_version() call, on one representative item,
        not once per dataset item -- an n-way re-run for every item would
        multiply the whole run's LLM-call cost by n.
        """
        responses = [
            self.agent.execute(
                version=prompt_version,
                context=context,
                question=question,
                custom_template=custom_template,
                model=self.model,
            )
            for _ in range(n)
        ]

        baseline = responses[0]
        matches = sum(1 for response in responses if response == baseline)
        ci = WilsonScore.interval(matches, n)

        return {
            "determinism_matches": matches,
            "determinism_n": n,
            "determinism_rate": matches / n,
            "determinism_rate_ci_lower": ci.lower,
            "determinism_rate_ci_upper": ci.upper,
        }

    def evaluate_version(self, prompt_version: str, custom_template: Optional[str] = None) -> Dict[str, float]:
        dataset = self.load_dataset()
        
        self.mlflow_logger.start_trace(run_name=f"eval_{prompt_version}")
        mlflow.log_param("prompt_version", prompt_version)
        mlflow.log_param("is_custom_prompt", custom_template is not None)
        mlflow.log_param("model", self.model or "default")
        
        total_faithfulness = 0.0
        total_relevance = 0.0
        total_hallucination = 0.0
        latencies_seconds = []

        for idx, item in enumerate(dataset):
            context = item["context"]
            question = item["question"]

            start = time.perf_counter()
            response = self.agent.execute(
                version=prompt_version,
                context=context,
                question=question,
                custom_template=custom_template,
                model=self.model,
            )
            latencies_seconds.append(time.perf_counter() - start)

            # --- DÜZELTME BURADA: Ayrı ayrı fonksiyonları çağırıyoruz ---
            f_score = self.llm_evaluator.evaluate_faithfulness(
                context=context, 
                response=response
            )
            r_score = self.llm_evaluator.evaluate_relevance(
                query=question, 
                response=response
            )
            
            h_score = float(
                self.hallucination_judge.hallucinates(context=context, response=response)
            )
            
            total_faithfulness += f_score
            total_relevance += r_score
            total_hallucination += h_score
            
            self.mlflow_logger.log_llm_call(
                model_name="local-llm", 
                prompt=f"[{prompt_version}] {question}",
                response=response
            )
            
            mlflow.log_metrics({
                "faithfulness": f_score,
                "relevance": r_score,
                "hallucination": h_score
            }, step=idx)
            
        num_cases = len(dataset)
        hallucination_ci = WilsonScore.interval(round(total_hallucination), num_cases)
        latency_stats = compute_latency_stats(latencies_seconds)
        determinism = self._check_determinism(
            prompt_version,
            dataset[0]["context"],
            dataset[0]["question"],
            custom_template,
        )

        avg_metrics = {
            "avg_faithfulness": total_faithfulness / num_cases,
            "avg_relevance": total_relevance / num_cases,
            # Share of answers with an unsupported fact (yes/no judge).
            "avg_hallucination": total_hallucination / num_cases,
            "hallucination_ci_lower": hallucination_ci.lower,
            "hallucination_ci_upper": hallucination_ci.upper,
            "latency_p50_seconds": latency_stats.p50,
            "latency_p95_seconds": latency_stats.p95,
            "latency_p99_seconds": latency_stats.p99,
            **determinism,
            # FIX (Faz 0.2): previously omitted -> PromptComparisonNode always
            # received empty context/response, same contract bug as the RAG
            # benchmark node. We surface the last dataset item's context and
            # generated response so downstream nodes (e.g. the LLM-judge
            # scorer) have real content to evaluate.
            "context": context,
            "response": response
        }

        # MLflow metrics are numbers; context and response are text.
        mlflow.log_metrics(
            {name: value for name, value in avg_metrics.items() if isinstance(value, (int, float))}
        )
        self.mlflow_logger.end_trace()
        
        return avg_metrics