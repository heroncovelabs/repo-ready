"""Lint acceptance criteria for vague or untestable statements.

Pure standard library.  :func:`lint_contract_criteria` reads the acceptance
criteria of a Graded job contract and flags statements that a reviewer could
not check mechanically: statements that name no concrete file path, give no
verifiable condition, or lean on vague wording.  The same rules apply whether
the job targets a public repo or a private repo.

A criterion is a :class:`Criterion`, a mapping with ``statement`` and an
optional ``id`` (other keys such as ``must`` are ignored), or a bare statement
string.  A contract mapping with a ``criteria`` list may be passed in place of
the list itself.  When no ``id`` is given, a leading ``C1:``-style label on the
statement is used, and failing that the criterion's 1-based position as
``#1``, ``#2`` and so on.  A leading label is always stripped before the
statement is linted, so ``"C1: ..."`` is judged on its text alone.

The report is an :class:`AmbiguityReport` of findings in input order, then in
:data:`RULES` order, then by term:

``empty_statement`` (error)
    The statement is blank once its label is stripped.  No other rule runs.
``missing_verifiable_condition`` (error)
    No observable outcome such as ``passes``, ``raises``, ``returns``,
    ``exit code``, ``contains``, ``at most`` or a comparison operator.
``missing_file_path`` (warning)
    No concrete file path such as ``src/pkg/mod.py`` or ``README.md``.  A
    path without a known extension counts only inside backticks.
``vague_term`` (warning)
    One finding per distinct vague term, such as ``properly`` or ``robust``.
``too_short`` (warning)
    Fewer than ``min_words`` words.
``weak_modal`` (info)
    One finding per distinct non-binding modal, such as ``should`` or ``may``.

Findings hold no timestamps and depend only on the criteria given.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "RULES",
    "SEVERITIES",
    "VAGUE_TERMS",
    "WEAK_MODALS",
    "AmbiguityFinding",
    "AmbiguityReport",
    "Criterion",
    "lint_contract_criteria",
    "render_markdown",
]

#: Rule identifiers, in the order findings for one criterion are reported.
RULES = (
    "empty_statement",
    "missing_verifiable_condition",
    "missing_file_path",
    "vague_term",
    "too_short",
    "weak_modal",
)
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}
_RULE_SEVERITY = {
    "empty_statement": "error",
    "missing_verifiable_condition": "error",
    "missing_file_path": "warning",
    "vague_term": "warning",
    "too_short": "warning",
    "weak_modal": "info",
}

#: Finding severities, most severe first.
SEVERITIES = ("error", "warning", "info")

#: Words and phrases that make a statement a matter of opinion.
VAGUE_TERMS = (
    "adequate",
    "adequately",
    "and so on",
    "appropriate",
    "appropriately",
    "as needed",
    "better",
    "clean",
    "cleanly",
    "comprehensive",
    "correctly",
    "easily",
    "easy",
    "efficient",
    "efficiently",
    "etc",
    "fast",
    "good",
    "high quality",
    "high-quality",
    "if applicable",
    "if possible",
    "improve",
    "improved",
    "intuitive",
    "nice",
    "optimal",
    "properly",
    "reasonable",
    "reasonably",
    "robust",
    "seamless",
    "seamlessly",
    "thorough",
    "thoroughly",
    "user-friendly",
    "various",
    "where applicable",
    "where possible",
)

#: Modals that leave it open whether the condition is required.
WEAK_MODALS = ("could", "ideally", "may", "might", "should")

_DEFAULT_MIN_WORDS = 4
_LABEL = re.compile(r"^\s*([A-Za-z]{1,10}\d+)\s*:\s*")
_CODE_SPAN = re.compile(r"`([^`]+)`")
_FILE_EXTENSIONS = frozenset(
    {
        "c", "cfg", "cpp", "css", "csv", "go", "h", "html", "ini", "java", "js",
        "json", "jsx", "kt", "lock", "md", "py", "pyi", "rb", "rs", "rst", "sh",
        "sql", "toml", "ts", "tsx", "txt", "xml", "yaml", "yml",
    }
)
_BARE_FILENAMES = frozenset({"CODEOWNERS", "Dockerfile", "LICENSE", "Makefile"})
_PATH_CHARS = re.compile(r"^[\w./-]+$")
_TOKEN_TRIM = "\"'()[]{}<>,;:!?"
_VERIFIABLE = re.compile(
    r"\b(?:"
    r"pass(?:es|ed)?|fail(?:s|ed)?|return(?:s|ed)?|raise(?:s|d)?|"
    r"exit(?:s)?\s+(?:with\s+)?(?:code|status)|exit\s+code|"
    r"equal(?:s|ed)?|match(?:es|ed)?|contain(?:s|ed)?|exist(?:s|ed)?|"
    r"emit(?:s|ted)?|reject(?:s|ed)?|produce(?:s|d)?|assert(?:s|ed)?|"
    r"exactly|at\s+least|at\s+most|no\s+more\s+than|fewer\s+than|"
    r"less\s+than|greater\s+than|more\s+than|within"
    r")\b"
    r"|==|!=|<=|>=|(?<![-=])[<>](?![-=])"
)


@dataclass(frozen=True)
class Criterion:
    """One acceptance criterion: its identifier and statement text."""

    id: str
    statement: str


@dataclass(frozen=True)
class AmbiguityFinding:
    """One problem found in one criterion.

    ``rule`` is one of :data:`RULES` and ``severity`` one of
    :data:`SEVERITIES`.  ``term`` is the matched word for ``vague_term`` and
    ``weak_modal`` findings and ``None`` otherwise.
    """

    criterion_id: str
    rule: str
    severity: str
    term: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AmbiguityReport:
    """The lint result: how many criteria were read and their findings."""

    criteria_checked: int
    findings: tuple[AmbiguityFinding, ...]

    @property
    def ok(self) -> bool:
        """``True`` when there are no ``error`` or ``warning`` findings."""
        return not any(f.severity in ("error", "warning") for f in self.findings)

    @property
    def clean(self) -> bool:
        """``True`` when there are no findings at all."""
        return not self.findings

    @property
    def flagged_ids(self) -> tuple[str, ...]:
        """Ids of criteria with an ``error`` or ``warning`` finding, in input order."""
        ids: dict[str, None] = {}
        for finding in self.findings:
            if finding.severity != "info":
                ids.setdefault(finding.criterion_id, None)
        return tuple(ids)

    @property
    def rule_totals(self) -> dict[str, int]:
        """Number of findings per rule, in :data:`RULES` order."""
        return {rule: sum(f.rule == rule for f in self.findings) for rule in RULES}

    @property
    def severity_totals(self) -> dict[str, int]:
        """Number of findings per severity, in :data:`SEVERITIES` order."""
        return {s: sum(f.severity == s for f in self.findings) for s in SEVERITIES}

    def for_criterion(self, criterion_id: str) -> tuple[AmbiguityFinding, ...]:
        """Findings for ``criterion_id``, in report order."""
        return tuple(f for f in self.findings if f.criterion_id == criterion_id)

    def to_dict(self) -> dict[str, object]:
        return {
            "criteria_checked": self.criteria_checked,
            "total_findings": len(self.findings),
            "rule_totals": self.rule_totals,
            "severity_totals": self.severity_totals,
            "flagged_ids": list(self.flagged_ids),
            "clean": self.clean,
            "ok": self.ok,
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _split_label(text: str) -> tuple[str | None, str]:
    match = _LABEL.match(text)
    if match is None:
        return None, text.strip()
    return match.group(1), text[match.end():].strip()


def _coerce_criterion(item: object, index: int) -> Criterion:
    if isinstance(item, Criterion):
        raw_id: object = item.id
        statement: object = item.statement
    elif isinstance(item, str):
        raw_id, statement = None, item
    elif isinstance(item, Mapping):
        if "statement" not in item:
            raise ValueError(f"criterion {index} has no statement")
        raw_id, statement = item.get("id"), item["statement"]
    else:
        raise TypeError(
            f"criterion {index}: expected a Criterion, mapping or statement string, "
            f"got {type(item).__name__}"
        )
    if not isinstance(statement, str):
        raise TypeError(f"criterion {index}: statement must be a string, got {statement!r}")
    label, text = _split_label(statement)
    if raw_id is None:
        criterion_id = label or f"#{index + 1}"
    elif isinstance(raw_id, str):
        criterion_id = raw_id.strip()
        if not criterion_id:
            raise ValueError(f"criterion {index}: id must not be blank")
    else:
        raise TypeError(f"criterion {index}: id must be a string, got {raw_id!r}")
    return Criterion(id=criterion_id, statement=text)


def _criteria(source: object) -> list[Criterion]:
    if isinstance(source, Mapping):
        if "criteria" not in source:
            raise ValueError("contract mapping has no 'criteria' key")
        source = source["criteria"]
    if source is None or isinstance(source, (str, bytes, Mapping)) or not isinstance(
        source, Iterable
    ):
        raise TypeError(f"criteria must be an iterable of criteria, got {type(source).__name__}")
    criteria = [_coerce_criterion(item, index) for index, item in enumerate(source)]
    seen: set[str] = set()
    for criterion in criteria:
        if criterion.id in seen:
            raise ValueError(f"duplicate criterion id: {criterion.id!r}")
        seen.add(criterion.id)
    return criteria


def _is_path(token: str, *, quoted: bool) -> bool:
    """Whether ``token`` names a file or directory.

    A token with a known file extension or a well-known bare file name is a
    path anywhere; a slash-separated token without one only inside backticks,
    so prose such as ``and/or`` is not mistaken for a path.
    """
    token = token.strip(_TOKEN_TRIM).rstrip(".")
    if not token or "://" in token or not _PATH_CHARS.match(token):
        return False
    name = token.rstrip("/").rsplit("/", 1)[-1]
    if name in _BARE_FILENAMES:
        return True
    stem, dot, extension = name.rpartition(".")
    if dot and stem.strip(".") and extension.lower() in _FILE_EXTENSIONS:
        return True
    return quoted and "/" in token and any(part for part in token.split("/"))


def _has_path(statement: str) -> bool:
    for span in _CODE_SPAN.findall(statement):
        if any(_is_path(token, quoted=True) for token in span.split()):
            return True
    prose = _CODE_SPAN.sub(" ", statement)
    return any(_is_path(token, quoted=False) for token in prose.split())


def _matched_terms(statement: str, terms: Iterable[str]) -> list[str]:
    """Distinct ``terms`` found in the prose of ``statement``, in sorted order."""
    prose = _CODE_SPAN.sub(" ", statement).lower()
    found = []
    for term in sorted(set(terms)):
        pattern = r"(?<![\w-])" + re.escape(term).replace(r"\ ", r"\s+") + r"(?![\w-])"
        if re.search(pattern, prose):
            found.append(term)
    return found


def _finding(
    criterion: Criterion, rule: str, message: str, term: str | None = None
) -> AmbiguityFinding:
    return AmbiguityFinding(
        criterion_id=criterion.id,
        rule=rule,
        severity=_RULE_SEVERITY[rule],
        term=term,
        message=f"{criterion.id}: {message}",
    )


def _lint_one(
    criterion: Criterion,
    min_words: int,
    require_path: bool,
    vague_terms: tuple[str, ...],
) -> list[AmbiguityFinding]:
    statement = criterion.statement
    if not statement:
        return [_finding(criterion, "empty_statement", "statement is empty")]
    findings: list[AmbiguityFinding] = []
    if not _VERIFIABLE.search(_CODE_SPAN.sub(" ", statement)):
        findings.append(
            _finding(
                criterion,
                "missing_verifiable_condition",
                "statement names no observable outcome such as passes, raises, "
                "returns, exit code or a numeric bound",
            )
        )
    if require_path and not _has_path(statement):
        findings.append(
            _finding(criterion, "missing_file_path", "statement names no concrete file path")
        )
    for term in _matched_terms(statement, vague_terms):
        findings.append(
            _finding(criterion, "vague_term", f"vague term {term!r} cannot be checked", term)
        )
    words = len(statement.split())
    if words < min_words:
        findings.append(
            _finding(
                criterion,
                "too_short",
                f"statement has {words} word(s); at least {min_words} expected",
            )
        )
    for modal in _matched_terms(statement, WEAK_MODALS):
        findings.append(
            _finding(
                criterion,
                "weak_modal",
                f"modal {modal!r} leaves it open whether the condition is required",
                modal,
            )
        )
    return findings


def _extra_terms(raw: object) -> tuple[str, ...]:
    if raw is None or isinstance(raw, (str, bytes, Mapping)) or not isinstance(raw, Iterable):
        raise TypeError("extra_vague_terms must be an iterable of strings")
    terms = []
    for term in raw:
        if not isinstance(term, str):
            raise TypeError(f"vague term must be a string, got {term!r}")
        cleaned = " ".join(term.lower().split())
        if not cleaned:
            raise ValueError("vague term must not be blank")
        terms.append(cleaned)
    return tuple(terms)


def lint_contract_criteria(
    criteria: Iterable[Criterion | Mapping[str, object] | str] | Mapping[str, object],
    *,
    min_words: int = _DEFAULT_MIN_WORDS,
    require_path: bool = True,
    extra_vague_terms: Iterable[str] = (),
) -> AmbiguityReport:
    """Flag vague or untestable acceptance criteria.

    Args:
        criteria: The criteria as :class:`Criterion` objects, mappings with
            ``statement`` and optional ``id``, or statement strings; or a
            contract mapping holding them under ``criteria``.
        min_words: Fewest words a statement may have before ``too_short`` is
            reported (default 4).
        require_path: Report ``missing_file_path`` (default ``True``).
        extra_vague_terms: Terms flagged as ``vague_term`` in addition to
            :data:`VAGUE_TERMS`, matched case-insensitively as whole words.

    Returns:
        An :class:`AmbiguityReport` whose findings follow input order, then
        :data:`RULES` order, then term.

    Raises:
        TypeError: When ``criteria`` is not an iterable of criteria, an item,
            statement or id has the wrong type, ``min_words`` is not an
            integer, or ``extra_vague_terms`` is not an iterable of strings.
        ValueError: When a mapping has no ``statement``, a contract mapping
            has no ``criteria``, an id is blank or repeated, ``min_words`` is
            below 1, or an extra vague term is blank.
    """
    if isinstance(min_words, bool) or not isinstance(min_words, int):
        raise TypeError(f"min_words must be an integer, got {min_words!r}")
    if min_words < 1:
        raise ValueError(f"min_words must be at least 1, got {min_words}")
    vague_terms = VAGUE_TERMS + _extra_terms(extra_vague_terms)
    parsed = _criteria(criteria)
    findings: list[AmbiguityFinding] = []
    for criterion in parsed:
        findings += _lint_one(criterion, min_words, bool(require_path), vague_terms)
    return AmbiguityReport(criteria_checked=len(parsed), findings=tuple(findings))


def render_markdown(report: AmbiguityReport) -> str:
    """Render ``report`` as a Markdown review note for a Graded job."""
    if not isinstance(report, AmbiguityReport):
        raise TypeError(f"expected an AmbiguityReport, got {type(report).__name__}")
    lines = [
        "## Acceptance criteria ambiguity check",
        "",
        f"Criteria checked: {report.criteria_checked}. "
        f"Findings: {len(report.findings)}.",
        "",
    ]
    if report.clean:
        lines.append("No vague or untestable criteria found.")
    else:
        lines += ["| Criterion | Severity | Rule | Detail |", "| --- | --- | --- | --- |"]
        for f in report.findings:
            detail = f.message.split(": ", 1)[-1].replace("|", "\\|")
            lines.append(f"| {f.criterion_id} | {f.severity} | {f.rule} | {detail} |")
    lines += ["", "The Ormas team", ""]
    return "\n".join(lines)
