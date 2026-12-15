"""Errors of the promptops-lab domain."""


class PromptNotFoundError(LookupError):
    """No built-in or saved prompt has this version."""


class InvalidTemplateError(ValueError):
    """A template is not usable, e.g. a placeholder is missing."""
