"""Strict ``${VAR}`` substitution from an explicit mapping.

:func:`substitute` supports exactly two placeholder forms:

- ``${VAR}`` is replaced with ``mapping["VAR"]``, which may be empty.  A name
  absent from the mapping is an error.
- ``${VAR:-default}`` is replaced with ``mapping["VAR"]`` when that value is
  present and non-empty, otherwise with ``default`` (as in POSIX shells).

Names match ``[A-Za-z_][A-Za-z0-9_]*``.  A default is literal text that ends at
the first ``}``; it may be empty but may not span lines or contain ``${``.

Substitution fails closed: any other text starting with ``${`` is a syntax error
rather than being passed through.  A ``$`` not followed by ``{`` is ordinary
text, and there is no escape sequence (``$${VAR}`` yields ``$`` followed by the
value of ``VAR``).

The process environment is never consulted, inserted values and defaults are
never expanded again, and error messages never include values or defaults.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

_PLACEHOLDER_RE = re.compile(
    r"\$\{(?:(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}\r\n]*))?\})?"
)


class TemplateSubstitutionError(ValueError):
    """Base class for errors raised by :func:`substitute`."""


class TemplateSyntaxError(TemplateSubstitutionError):
    """A ``${`` does not start a supported placeholder.

    ``line`` and ``column`` are the 1-based position of its ``$``.
    """

    def __init__(self, line: int, column: int) -> None:
        super().__init__(f"invalid placeholder at line {line}, column {column}")
        self.line = line
        self.column = column


class MissingVariableError(TemplateSubstitutionError):
    """Variables used without a default are absent from the mapping.

    ``names`` holds every such variable, sorted and de-duplicated.
    """

    def __init__(self, names: tuple[str, ...]) -> None:
        super().__init__(f"missing template variables: {', '.join(names)}")
        self.names = names


def substitute(template: str, mapping: Mapping[str, str]) -> str:
    """Return ``template`` with every placeholder replaced using ``mapping``.

    Nothing is returned unless the whole template can be substituted.  Raises
    :class:`TemplateSyntaxError` for the first invalid placeholder,
    :class:`MissingVariableError` naming all missing variables, and
    :class:`TypeError` if a referenced mapping value is not a string.
    """
    missing: set[str] = set()

    def replace(match: re.Match[str]) -> str:
        name, default = match.group("name", "default")
        if name is None or (default is not None and "${" in default):
            start = match.start()
            line = template.count("\n", 0, start) + 1
            column = start - template.rfind("\n", 0, start)
            raise TemplateSyntaxError(line, column)

        # A membership test keeps mappings such as defaultdict from inventing values.
        if name not in mapping:
            if default is None:
                missing.add(name)
                return ""
            return default

        value = mapping[name]
        if not isinstance(value, str):
            raise TypeError(f"template variable {name} must be a string")
        if not value and default is not None:
            return default
        return value

    result = _PLACEHOLDER_RE.sub(replace, template)
    if missing:
        raise MissingVariableError(tuple(sorted(missing)))
    return result
