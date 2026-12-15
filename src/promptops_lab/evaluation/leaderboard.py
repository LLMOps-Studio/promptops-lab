"""The latest evaluation of each (prompt version, model) pair."""

from typing import Any

from promptops_lab.models import LeaderboardRow


class Leaderboard:
    """In memory: the lab keeps results until it restarts. MLflow keeps them
    for good."""

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str], LeaderboardRow] = {}

    def record(
        self, version: str, model: str, metrics: dict[str, Any], n: int
    ) -> LeaderboardRow:
        row = LeaderboardRow(
            prompt_version=version,
            model=model,
            n=n,
            **{
                name: metrics[name]
                for name in LeaderboardRow.model_fields
                if name not in {"prompt_version", "model", "n"}
            },
        )
        self._rows[(version, model)] = row
        return row

    def rows(self) -> list[LeaderboardRow]:
        """Best faithfulness first; equal ones by lower hallucination."""
        return sorted(
            self._rows.values(),
            key=lambda row: (-row.avg_faithfulness, row.avg_hallucination),
        )
