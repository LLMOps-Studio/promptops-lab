"""Line diff of two prompt templates."""

import difflib

from promptops_lab.models import DiffLine, PromptDiff


class PromptDiffer:
    @staticmethod
    def diff(base: str, head: str, base_label: str, head_label: str) -> PromptDiff:
        lines = []
        for line in difflib.ndiff(base.splitlines(), head.splitlines()):
            op, text = line[:1], line[2:]
            if op in (" ", "-", "+"):
                lines.append(DiffLine(op=op, text=text))
        return PromptDiff(base=base_label, head=head_label, lines=lines)
