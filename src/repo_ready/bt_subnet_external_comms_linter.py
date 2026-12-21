"""Lint outbound documentation and announcements before they are published.

:func:`lint_external_comms` is a pure, offline, standard-library check over
``{path: content}`` documents.  Content is ``str``, or ``bytes`` decoded as
UTF-8 with replacement.  Nothing is read from disk.  Findings come in five
categories:

``personal-name``
    Names listed in the policy, sign-offs by anyone other than
    "The Ormas team", non-role email addresses and ``@`` mentions.
``blocked-term``
    Terms listed in the policy, such as model or inference provider names.
``deprecated-mode``
    Retired task-mode wording; review-backed work is called *Graded*.
``terminology``
    Wording other than "public repo", "private repo" and "Graded".
``pricing-leak``
    Private reserve, margin, markup, take-rate and cost-basis internals.

No personal or vendor names are built in: callers supply them through
:class:`CommsLintPolicy`.  The default retired task modes are a starting set
that callers can replace.  Matching ignores case (except for the
capitalisation of "Graded"), and the words of a phrase may be separated by
spaces, hyphens, underscores or a line break.

``@`` mentions are not looked for inside Markdown code, so decorators are not
reported; every other rule also applies to code.  These are pattern checks:
a clean result does not replace a human read-through.

Findings never repeat the matched text, so a report cannot leak what it
found.  They are sorted by ``(path, line, column, category, rule)`` with
1-based positions, so the output depends only on the arguments.

``TypeError`` is raised for arguments of the wrong type and ``ValueError`` for
blank paths, names, terms or modes and for an unknown report format.
"""

from __future__ import annotations

import bisect
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

__all__ = [
    "DEFAULT_DEPRECATED_MODES",
    "SIGNATURE",
    "CommsFinding",
    "CommsLintPolicy",
    "lint_external_comms",
    "render_findings",
]

SIGNATURE = "The Ormas team"

DEFAULT_DEPRECATED_MODES: Mapping[str, str] = MappingProxyType(
    {
        "verified mode": "Graded",
        "verified task": "Graded task",
        "reviewed mode": "Graded",
        "review mode": "Graded",
        "scored mode": "Graded",
        "ungraded mode": "Not Graded",
    }
)

_ROLE_MAILBOXES = frozenset(
    {
        "admin", "billing", "contact", "docs", "hello", "help", "info", "legal",
        "no-reply", "noreply", "press", "privacy", "security", "support", "team",
    }
)

_PERSONAL = "personal-name"
_BLOCKED = "blocked-term"
_DEPRECATED = "deprecated-mode"
_TERMINOLOGY = "terminology"
_PRICING = "pricing-leak"

# Word edges that treat "_" as a separator, so identifiers are matched too.
_START = r"(?<![^\W_])"
_END = r"(?![^\W_])"
# Between the words of a phrase: at most one line break, never a blank line.
_GAP = r"(?:[ \t_-]+|[ \t]*\r?\n[ \t>]*)"


def _phrase(words: str, *, plural: bool = True) -> str:
    body = _GAP.join(re.escape(word) for word in re.split(r"[\s_-]+", words.strip()))
    return f"{_START}(?:{body}){'s?' if plural else ''}{_END}"


def _rule(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


_PERCENT = r"\d+(?:\.\d+)?[ \t]*(?:%|percent\b|bps\b)"

_PRICING_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private-reserve",
        _rule(
            f"{_START}(?:private|internal|hidden|secret){_GAP}reserves?{_END}"
            f"|{_START}reserve{_GAP}(?:price|amount|rate|floor|value|ticks){_END}"
        ),
    ),
    (
        "margin",
        _rule(
            f"{_START}(?:profit|gross|net|platform|internal|our){_GAP}margins?{_END}"
            f"|{_START}margin{_GAP}(?:target|rate|percent|percentage|bps|ticks){_END}"
            f"|{_START}margin{_GAP}(?:of|is|at){_GAP}{_PERCENT}"
            f"|{_START}{_PERCENT}{_GAP}margins?{_END}"
        ),
    ),
    ("take-rate", _rule(_phrase("take rate"))),
    (
        "markup",
        _rule(
            f"{_START}(?:price|our|internal){_GAP}mark-?up{_END}"
            f"|{_START}mark-?up{_GAP}(?:of{_GAP})?{_PERCENT}"
            f"|{_START}{_PERCENT}{_GAP}mark-?up{_END}"
        ),
    ),
    (
        "internal-cost",
        _rule(
            f"{_START}(?:internal|wholesale){_GAP}(?:pricing|price|cost)s?{_END}"
            f"|{_phrase('cost basis', plural=False)}"
        ),
    ),
)

# (rule, pattern, suggested wording)
_TERMINOLOGY_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "public-repo",
        _rule(
            f"{_START}(?:public{_GAP}(?:repository|repositories)"
            f"|open{_GAP}(?:source{_GAP})?(?:repo|repos|repository|repositories)){_END}"
        ),
        "public repo",
    ),
    (
        "private-repo",
        _rule(
            f"{_START}(?:private{_GAP}(?:repository|repositories)"
            f"|closed{_GAP}(?:source{_GAP})?(?:repo|repos|repository|repositories)){_END}"
        ),
        "private repo",
    ),
    (
        "graded-capitalisation",
        re.compile(
            rf"{_START}(?:graded|GRADED)(?={_GAP}(?i:tasks?|jobs?|modes?|contracts?){_END})"
        ),
        "Graded",
    ),
)

_EMAIL = re.compile(r"(?<![\w.+-])([\w.+-]+)@[\w-]+(?:\.[\w-]+)+")
# A trailing "/" is a package scope; "(" is a decorator or an annotation.
_MENTION = re.compile(r"(?<![\w.+@/`-])@[A-Za-z](?:[\w-]*\w)?(?![\w/(-]|\.\w)")
_CODE = re.compile(
    r"^[ \t]*(`{3,}|~{3,}).*?(?:^[ \t]*\1[`~]*[ \t]*$|\Z)|(`+)(?:(?!\n\n).)+?\2",
    re.MULTILINE | re.DOTALL,
)

_CLOSING = _rule(
    r"^[ \t]*(?:(?:best|kind|warm)(?: regards| wishes)?|regards|cheers|thanks"
    r"|thank you|sincerely)[ \t]*,[ \t]*$"
)
_ATTRIBUTION = _rule(
    r"^[ \t>*_]*(?:(?:signed|written|posted|authored)(?:[ \t]+by\b|[ \t]*[,:])"
    r"|(?:author|contact|maintainer)[ \t]*:)[ \t*_]*(?P<signer>\S.*)$"
)
_DASH_SIGNATURE = re.compile(r"^[ \t]*(?:\u2014|\u2013|--)[ \t]*(?P<signer>\S.*)$")
# One to four capitalised words and nothing else, i.e. shaped like a signature.
_NAME_SHAPE = re.compile(r"(?:[A-Z][\w'.-]*)(?:[ \t]+[A-Z][\w'.-]*){0,3}")


@dataclass(frozen=True)
class CommsFinding:
    """One problem in an outbound document, located without quoting it."""

    path: str
    line: int
    column: int
    category: str
    rule: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "line": self.line,
            "column": self.column,
            "category": self.category,
            "rule": self.rule,
            "message": self.message,
        }


@dataclass(frozen=True)
class CommsLintPolicy:
    """Caller-supplied names and terms to reject.

    ``deprecated_modes`` maps each retired phrase to its replacement and
    replaces :data:`DEFAULT_DEPRECATED_MODES`.
    """

    personal_names: tuple[str, ...] = ()
    blocked_terms: tuple[str, ...] = ()
    deprecated_modes: Mapping[str, str] = field(
        default_factory=lambda: DEFAULT_DEPRECATED_MODES
    )

    def __post_init__(self) -> None:
        for label in ("personal_names", "blocked_terms"):
            values = getattr(self, label)
            if isinstance(values, str):
                raise TypeError(f"{label} must be a collection of strings, not a string")
            values = tuple(values)
            for value in values:
                _require_text(value, label)
            object.__setattr__(self, label, tuple(sorted(set(values))))
        if not isinstance(self.deprecated_modes, Mapping):
            raise TypeError("deprecated_modes must be a mapping")
        modes = dict(self.deprecated_modes)
        for mode, replacement in modes.items():
            _require_text(mode, "deprecated_modes")
            _require_text(replacement, "deprecated_modes")
        object.__setattr__(self, "deprecated_modes", MappingProxyType(modes))


def lint_external_comms(
    documents: Mapping[str, str | bytes],
    policy: CommsLintPolicy | None = None,
) -> list[CommsFinding]:
    """Return sorted findings for ``documents``; an empty list means clean."""
    if not isinstance(documents, Mapping):
        raise TypeError(f"documents must be a mapping, got {type(documents).__name__}")
    if policy is None:
        policy = CommsLintPolicy()
    elif not isinstance(policy, CommsLintPolicy):
        raise TypeError(f"policy must be a CommsLintPolicy, got {type(policy).__name__}")

    findings: set[CommsFinding] = set()
    for raw_path, content in documents.items():
        _require_text(raw_path, "document paths")
        path = raw_path.strip().replace("\\", "/")
        if isinstance(content, bytes):
            text = content.decode("utf-8-sig", "replace")
        elif isinstance(content, str):
            text = content.removeprefix("\ufeff")
        else:
            raise TypeError(
                f"content for {path!r} must be str or bytes, got {type(content).__name__}"
            )
        line_starts = [0] + [match.end() for match in re.finditer("\n", text)]
        for offset, category, rule, message in _scan(text, policy):
            line = bisect.bisect_right(line_starts, offset)
            column = offset - line_starts[line - 1] + 1
            findings.add(CommsFinding(path, line, column, category, rule, message))
    return sorted(
        findings,
        key=lambda f: (f.path, f.line, f.column, f.category, f.rule, f.message),
    )


def render_findings(findings: list[CommsFinding], fmt: str = "text") -> str:
    """Render ``findings``, in the order given, as ``"text"`` or ``"json"``."""
    if fmt == "json":
        return json.dumps([f.to_dict() for f in findings], indent=2, sort_keys=True)
    if fmt != "text":
        raise ValueError(f"unknown format {fmt!r}; expected 'text' or 'json'")
    if not findings:
        return "external comms lint: no findings"
    return "\n".join(
        f"{f.path}:{f.line}:{f.column}: [{f.category}] {f.rule}: {f.message}"
        for f in findings
    )


def _require_text(value: object, label: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{label} must contain strings, got {type(value).__name__}")
    if not value.strip(" \t\r\n_-"):
        raise ValueError(f"{label} must not contain blank values")


def _scan(text: str, policy: CommsLintPolicy) -> Iterator[tuple[int, str, str, str]]:
    """Yield ``(offset, category, rule, message)`` for every problem in ``text``."""
    for name in policy.personal_names:
        for match in _rule(_phrase(name, plural=False)).finditer(text):
            yield match.start(), _PERSONAL, "listed-name", f'remove the name; sign as "{SIGNATURE}"'
    for term in policy.blocked_terms:
        for match in _rule(_phrase(term)).finditer(text):
            yield match.start(), _BLOCKED, "listed-term", "remove the blocked term"
    for mode, replacement in policy.deprecated_modes.items():
        for match in _rule(_phrase(mode)).finditer(text):
            yield match.start(), _DEPRECATED, "retired-mode", f'use "{replacement}"'
    for rule, regex, preferred in _TERMINOLOGY_RULES:
        for match in regex.finditer(text):
            yield match.start(), _TERMINOLOGY, rule, f'use "{preferred}"'
    for rule, regex in _PRICING_RULES:
        for match in regex.finditer(text):
            yield match.start(), _PRICING, rule, "remove internal pricing details"
    for match in _EMAIL.finditer(text):
        if match.group(1).lower() not in _ROLE_MAILBOXES:
            yield match.start(), _PERSONAL, "email-address", "use a role mailbox"
    prose = _CODE.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), text)
    for match in _MENTION.finditer(prose):
        yield match.start(), _PERSONAL, "mention", "remove the @ mention"
    for offset in _foreign_signatures(text):
        yield offset, _PERSONAL, "signature", f'sign as "{SIGNATURE}"'


def _foreign_signatures(text: str) -> Iterator[int]:
    """Yield the offset of each signature that is not :data:`SIGNATURE`."""
    offset = 0
    after_closing = False
    for line in text.split("\n"):
        stripped = line.strip()
        start = None
        if after_closing and stripped:
            after_closing = False
            signer = stripped.lstrip("*_ \u2014\u2013-")
            start = line.find(signer)
        else:
            match = _ATTRIBUTION.match(stripped) or _DASH_SIGNATURE.match(stripped)
            signer = match.group("signer") if match else ""
            if match:
                start = line.find(stripped) + match.start("signer")
        if start is not None:
            bare = signer.strip(" \t*_.")
            if bare.casefold() != SIGNATURE.casefold() and _NAME_SHAPE.fullmatch(bare):
                yield offset + start
        if _CLOSING.match(line.rstrip("\r")):
            after_closing = True
        offset += len(line) + 1
