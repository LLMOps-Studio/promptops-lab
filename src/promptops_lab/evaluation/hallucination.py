"""Hallucination check with a yes/no judge.

deepeval's HallucinationMetric needs strict JSON from the judge; small local
models (e.g. llama3.2:3b) often cannot give it, and the whole evaluation
failed. A one-word verdict works with them, and a share of yes/no answers
gets a Wilson interval like every other rate in LLMOps Studio.
"""

import re
from typing import ClassVar

from llmops_common.client.base import BaseLLMClient


class HallucinationJudge:
    PROMPT: ClassVar[str] = (
        "You check an answer against its context.\n"
        "CONTEXT: {context}\n"
        "ANSWER: {response}\n"
        "Does the ANSWER state any fact that the CONTEXT does not support? "
        "Reply with one word: yes or no."
    )
    VERDICT: ClassVar[re.Pattern[str]] = re.compile(r"\b(yes|no)\b", re.IGNORECASE)

    def __init__(self, client: BaseLLMClient, model: str | None = None) -> None:
        self.client = client
        self.model = model

    def hallucinates(self, context: str, response: str) -> bool:
        """True if the judge finds an unsupported fact.

        An answer with no yes/no counts as a hallucination: an unclear check
        must not raise the pass rate.
        """
        verdict = self.client.generate(
            prompt=self.PROMPT.format(context=context, response=response),
            model=self.model,
            options={"temperature": 0},
        )
        match = self.VERDICT.search(verdict)
        return match is None or match.group(1).lower() == "yes"
