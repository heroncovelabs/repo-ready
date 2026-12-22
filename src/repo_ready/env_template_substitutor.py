"""Strict ``${VAR}`` / ``${VAR:-default}`` substitution from an explicit mapping.

Values come only from the mapping passed by the caller; ``os.environ`` is never
consulted. Anything that cannot be resolved exactly raises instead of producing
partial output.

- ``${VAR}`` is replaced by ``variables["VAR"]``; an empty string is a valid
  value. If ``VAR`` is not in the mapping, :class:`MissingVariableError` is raised.
- ``${VAR:-default}`` uses ``default`` when ``VAR`` is missing or empty, as in
  POSIX shells. The default is literal text ending at the first ``}``; it may be
  empty, but may not contain ``${`` or a line break.
- Names are ASCII: ``[A-Za-z_][A-Za-z0-9_]*``.
- Every ``${`` must start one of the two forms above, otherwise
  :class:`TemplateSyntaxError` is raised.
- All other text, including ``$VAR`` and a lone ``$``, is copied unchanged.
  There is no escape syntax, so ``$${VAR}`` is ``$`` followed by ``${VAR}``.
- Substituted values and defaults are never expanded again.

Error messages carry variable names and positions only, never values or
defaults. Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

__all__ = [
    "MissingVariableError",
    "TemplateSubstitutionError",
    "TemplateSyntaxError",
    "substitute",
]

# The second alternative matches any ``${`` that is not a well-formed placeholder.
_TOKEN = re.compile(
    r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>(?:(?!\$\{)[^}\r\n])*))?\}"
    r"|(?P<invalid>\$\{)"
)


class TemplateSubstitutionError(ValueError):
    """Base class for substitution failures."""


class TemplateSyntaxError(TemplateSubstitutionError):
    """A ``${`` does not start a supported placeholder.

    ``line`` and ``column`` are the 1-based position of its ``$``.
    """

    def __init__(self, line: int, column: int) -> None:
        super().__init__(f"invalid placeholder at line {line}, column {column}")
        self.line = line
        self.column = column


class MissingVariableError(TemplateSubstitutionError):
    """Required variables are absent from the mapping.

    ``names`` holds every missing name, sorted and de-duplicated.
    """

    def __init__(self, names: Iterable[str]) -> None:
        self.names = tuple(sorted(set(names)))
        super().__init__(f"missing template variables: {', '.join(self.names)}")


def substitute(template: str, variables: Mapping[str, str]) -> str:
    """Return ``template`` with its placeholders resolved from ``variables``.

    Raises :class:`TemplateSyntaxError` for the first malformed placeholder,
    otherwise :class:`MissingVariableError` naming all missing variables, and
    :class:`TypeError` if a referenced variable's value is not a string.
    """
    missing: list[str] = []

    def resolve(match: re.Match[str]) -> str:
        if match["invalid"] is not None:
            start = match.start()
            line = template.count("\n", 0, start) + 1
            column = start - template.rfind("\n", 0, start)
            raise TemplateSyntaxError(line, column)

        name, default = match["name"], match["default"]
        if name not in variables:
            if default is None:
                missing.append(name)
                return ""
            return default
        value = variables[name]
        if not isinstance(value, str):
            raise TypeError(f"template variable {name} must be a str, not {type(value).__name__}")
        if not value and default is not None:
            return default
        return value

    result = _TOKEN.sub(resolve, template)
    if missing:
        raise MissingVariableError(missing)
    return result
