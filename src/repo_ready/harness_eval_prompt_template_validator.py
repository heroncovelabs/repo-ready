"""Validate task prompt templates for a public repo or private repo Graded run.

``validate_template`` checks one template for three classes of problem:

* unresolved placeholders: ``{{name}}`` markers that are not in the supplied
  set of allowed names, or that are malformed or unbalanced;
* forbidden terms: case-insensitive whole-word matches against a term list;
* bounded length: the template must be non-empty and at most ``max_length``
  characters.

Findings are returned in a deterministic order.  Only the standard library is
used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "DEFAULT_FORBIDDEN_TERMS",
    "DEFAULT_MAX_LENGTH",
    "Finding",
    "ValidationResult",
    "find_placeholders",
    "validate_template",
]

DEFAULT_MAX_LENGTH = 4000
DEFAULT_FORBIDDEN_TERMS = ("reserve", "margin", "TODO", "FIXME")

_PLACEHOLDER_RE = re.compile(r"\{\{(.*?)\}\}", re.DOTALL)
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class Finding:
    """One problem: a ``kind``, the offending ``value`` and a ``message``."""

    kind: str
    value: str
    message: str


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validation; ``ok`` is true only when there are no findings."""

    ok: bool
    findings: tuple[Finding, ...]
    length: int


def find_placeholders(template: str) -> list[str]:
    """Return the stripped contents of every ``{{...}}`` marker, in order."""
    if not isinstance(template, str):
        raise TypeError("template must be a str")
    return [m.group(1).strip() for m in _PLACEHOLDER_RE.finditer(template)]


def _clean_terms(terms: Iterable[str]) -> list[str]:
    if isinstance(terms, str):
        raise TypeError("forbidden_terms must be an iterable of str, not str")
    cleaned: set[str] = set()
    for term in terms:
        if not isinstance(term, str):
            raise TypeError("forbidden terms must be str")
        stripped = term.strip()
        if not stripped:
            raise ValueError("forbidden terms must not be empty")
        cleaned.add(stripped)
    return sorted(cleaned, key=lambda t: (t.lower(), t))


def validate_template(
    template: str,
    allowed_placeholders: Iterable[str] = (),
    forbidden_terms: Iterable[str] = DEFAULT_FORBIDDEN_TERMS,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> ValidationResult:
    """Validate ``template`` and return a :class:`ValidationResult`.

    Raises ``TypeError`` for non-str inputs and ``ValueError`` for a
    non-positive ``max_length`` or an empty forbidden term.
    """
    if not isinstance(template, str):
        raise TypeError("template must be a str")
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise TypeError("max_length must be an int")
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    if isinstance(allowed_placeholders, str):
        raise TypeError("allowed_placeholders must be an iterable of str")
    allowed = set()
    for name in allowed_placeholders:
        if not isinstance(name, str):
            raise TypeError("placeholder names must be str")
        allowed.add(name)
    terms = _clean_terms(forbidden_terms)

    findings: list[Finding] = []
    length = len(template)

    if not template.strip():
        findings.append(Finding("empty", "", "template is empty"))
    if length > max_length:
        findings.append(
            Finding(
                "too_long",
                str(length),
                f"template has {length} characters, limit is {max_length}",
            )
        )

    seen: set[str] = set()
    for name in find_placeholders(template):
        if name in seen:
            continue
        seen.add(name)
        if not _NAME_RE.fullmatch(name):
            findings.append(
                Finding("malformed_placeholder", name, f"malformed placeholder {name!r}")
            )
        elif name not in allowed:
            findings.append(
                Finding("unresolved_placeholder", name, f"unresolved placeholder {name!r}")
            )

    leftover = _PLACEHOLDER_RE.sub("", template)
    if "{{" in leftover or "}}" in leftover:
        findings.append(Finding("unbalanced_braces", "", "unbalanced placeholder braces"))

    for term in terms:
        pattern = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.IGNORECASE)
        if pattern.search(template):
            findings.append(Finding("forbidden_term", term, f"forbidden term {term!r}"))

    findings.sort(key=lambda f: (f.kind, f.value))
    return ValidationResult(not findings, tuple(findings), length)
