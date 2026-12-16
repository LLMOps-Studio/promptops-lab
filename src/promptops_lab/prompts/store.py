"""Prompt versions of the lab: the built-in seeds in the package, and the
versions saved on disk before the studio prompt store existed.

The store is read-only. New prompts are saved in llmops-studio
(``/api/v1/prompts``); the lab evaluates their text as a custom template.
"""

import os
import re
from pathlib import Path
from typing import ClassVar

import yaml

from promptops_lab.errors import PromptNotFoundError
from promptops_lab.models import PromptVersion


class PromptStore:
    FILE_NAME: ClassVar[str] = "support_agent.yaml"
    REQUIRED_VARIABLES: ClassVar[tuple[str, ...]] = ("context", "question")
    VERSION_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"^v(\d+)$")

    def __init__(
        self, builtin_dir: Path | None = None, saved_dir: Path | None = None
    ) -> None:
        self.builtin_dir = Path(builtin_dir or Path(__file__).parent)
        self.saved_dir = Path(
            saved_dir
            or os.getenv(
                "PROMPTOPS_PROMPTS_DIR", Path.home() / ".promptops" / "prompts"
            )
        )

    def versions(self) -> list[PromptVersion]:
        versions = [
            self._read(path, "builtin") for path in self._files(self.builtin_dir)
        ]
        versions += [self._read(path, "saved") for path in self._files(self.saved_dir)]
        return sorted(versions, key=lambda item: self._number(item.version))

    def get(self, version: str) -> PromptVersion:
        for directory, source in (
            (self.builtin_dir, "builtin"),
            (self.saved_dir, "saved"),
        ):
            path = directory / version / self.FILE_NAME
            if path.is_file():
                return self._read(path, source)
        raise PromptNotFoundError(f"No prompt template found for version '{version}'.")

    def _files(self, directory: Path) -> list[Path]:
        if not directory.is_dir():
            return []
        return [
            child / self.FILE_NAME
            for child in directory.iterdir()
            if self.VERSION_PATTERN.match(child.name)
            and (child / self.FILE_NAME).is_file()
        ]

    def _read(self, path: Path, source: str) -> PromptVersion:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return PromptVersion(
            version=path.parent.name,
            name=data.get("name", path.parent.name),
            description=data.get("description", ""),
            input_variables=data.get("input_variables", list(self.REQUIRED_VARIABLES)),
            template=data["template"],
            source=source,
        )

    def _number(self, version: str) -> int:
        match = self.VERSION_PATTERN.match(version)
        return int(match.group(1)) if match else 0
