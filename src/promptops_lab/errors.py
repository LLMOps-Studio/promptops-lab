"""Errors of the promptops-lab domain."""


class PromptNotFoundError(LookupError):
    """No built-in or saved prompt has this version."""
