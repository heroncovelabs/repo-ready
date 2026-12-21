"""Verify that every ontology claim cites at least one valid provenance source.

A :class:`Claim` carries the citations that back it.  Each citation is
classified by its form:

* ``commit:<sha>`` or a bare hex string of 7-40 or 64 characters is a
  commit SHA;
* ``decision:YYYY-MM-DD:<slug>`` is a dated decision record whose date must
  be a real calendar date;
* anything else is a repository-relative POSIX source file path.

:func:`verify_claims` returns a :class:`ProvenanceReport` in which a claim is
supported when at least one of its citations is valid.  The checks can be
tightened against the public repo or private repo being Graded:
``known_paths`` requires cited files to exist, ``known_commits`` requires each
SHA to resolve to exactly one commit, and ``as_of`` rejects decision records
dated after that day.  All results are sorted, so output is independent of
input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import PurePosixPath, PureWindowsPath

KIND_PATH = "path"
KIND_COMMIT = "commit"
KIND_DECISION = "decision"

_COMMIT_PREFIX = "commit:"
_DECISION_PREFIX = "decision:"
_HEX_RE = re.compile(r"[0-9a-fA-F]+")
_DECISION_RE = re.compile(r"(\d{4}-\d{2}-\d{2}):([A-Za-z0-9][A-Za-z0-9._-]*)")
_SHORT_SHA_MIN = 7
_SHA1_LEN = 40
_SHA256_LEN = 64
_GLOB_CHARS = frozenset("*?[")
_SIGNATURE = "-- The Ormas team"


class ProvenanceError(ValueError):
    """Raised for structurally malformed claims or verifier options."""


@dataclass(frozen=True)
class Claim:
    """An ontology claim and the raw citations offered as its provenance.

    ``citations`` is stored as a tuple of strings in the given order.
    """

    claim_id: str
    citations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.claim_id, str) or not self.claim_id.strip():
            raise ProvenanceError("claim_id must be a non-empty string")
        if isinstance(self.citations, str):
            raise ProvenanceError(
                f"claim {self.claim_id!r}: citations must be a sequence of strings"
            )
        try:
            citations = tuple(self.citations)
        except TypeError:
            raise ProvenanceError(
                f"claim {self.claim_id!r}: citations must be a sequence of strings"
            ) from None
        for citation in citations:
            if not isinstance(citation, str):
                raise ProvenanceError(
                    f"claim {self.claim_id!r}: citation must be a string, "
                    f"got {type(citation).__name__}"
                )
        object.__setattr__(self, "citations", citations)


@dataclass(frozen=True, order=True)
class Citation:
    """A valid citation: its ``kind``, normalized ``value`` and ``raw`` text."""

    kind: str
    value: str
    raw: str


@dataclass(frozen=True, order=True)
class CitationIssue:
    """A rejected citation with a stable ``reason`` code and readable detail."""

    raw: str
    reason: str
    detail: str


@dataclass(frozen=True)
class ClaimVerdict:
    """The outcome of checking every citation of one claim."""

    claim_id: str
    valid: tuple[Citation, ...]
    issues: tuple[CitationIssue, ...]

    @property
    def supported(self) -> bool:
        return bool(self.valid)


@dataclass(frozen=True)
class ProvenanceReport:
    """Verdicts for all claims, sorted by claim id."""

    verdicts: tuple[ClaimVerdict, ...]

    @property
    def ok(self) -> bool:
        return all(verdict.supported for verdict in self.verdicts)

    @property
    def unsupported_claim_ids(self) -> tuple[str, ...]:
        return tuple(v.claim_id for v in self.verdicts if not v.supported)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable summary of the report."""
        return {
            "ok": self.ok,
            "claims": len(self.verdicts),
            "unsupported": list(self.unsupported_claim_ids),
            "verdicts": [
                {
                    "claim_id": verdict.claim_id,
                    "supported": verdict.supported,
                    "valid": [
                        {"kind": c.kind, "value": c.value} for c in verdict.valid
                    ],
                    "issues": [
                        {"citation": i.raw, "reason": i.reason, "detail": i.detail}
                        for i in verdict.issues
                    ],
                }
                for verdict in self.verdicts
            ],
        }

    def render_text(self) -> str:
        """Return a plain-text summary signed by The Ormas team."""
        unsupported = self.unsupported_claim_ids
        lines = [
            f"Claim provenance: {len(self.verdicts) - len(unsupported)}"
            f"/{len(self.verdicts)} claim(s) supported"
        ]
        for verdict in self.verdicts:
            if verdict.supported:
                continue
            lines.append(f"- {verdict.claim_id}: no valid source cited")
            lines.extend(
                f"    {issue.raw!r}: {issue.reason} ({issue.detail})"
                for issue in verdict.issues
            )
        lines.append(_SIGNATURE)
        return "\n".join(lines)


def claims_from_records(records: Iterable[Mapping[str, object]]) -> tuple[Claim, ...]:
    """Build claims from mappings with an ``"id"`` and optional ``"sources"``.

    Raises :class:`ProvenanceError` for non-mapping records or bad fields.
    """
    claims = []
    for record in records:
        if not isinstance(record, Mapping):
            raise ProvenanceError(
                f"claim record must be a mapping, got {type(record).__name__}"
            )
        sources = record.get("sources", ())
        if sources is None:
            sources = ()
        claims.append(Claim(record.get("id"), sources))  # type: ignore[arg-type]
    return tuple(claims)


def classify_citation(
    raw: str,
    *,
    known_paths: frozenset[str] | None = None,
    known_commits: frozenset[str] | None = None,
    as_of: date | None = None,
) -> Citation | CitationIssue:
    """Return a :class:`Citation` if ``raw`` is valid, else a :class:`CitationIssue`.

    ``known_paths`` must hold normalized paths and ``known_commits`` full
    lowercase SHAs; :func:`verify_claims` prepares both.
    """
    text = raw.strip()
    if not text:
        return CitationIssue(raw, "empty", "citation is blank")
    if text.startswith(_COMMIT_PREFIX):
        return _check_commit(raw, text[len(_COMMIT_PREFIX) :].strip(), known_commits)
    if text.startswith(_DECISION_PREFIX):
        return _check_decision(raw, text[len(_DECISION_PREFIX) :].strip(), as_of)
    if _is_bare_sha(text):
        return _check_commit(raw, text, known_commits)
    return _check_path(raw, text, known_paths)


def verify_claims(
    claims: Iterable[Claim],
    *,
    known_paths: Iterable[str] | None = None,
    known_commits: Iterable[str] | None = None,
    as_of: date | None = None,
) -> ProvenanceReport:
    """Check every claim's citations and return a sorted report.

    Duplicate citations within a claim are reported once.  Raises
    :class:`ProvenanceError` for non-:class:`Claim` items, duplicate claim ids,
    malformed ``known_paths`` / ``known_commits`` entries or a non-date
    ``as_of``.
    """
    # datetime subclasses date but cannot be compared with one.
    if as_of is not None and (
        not isinstance(as_of, date) or isinstance(as_of, datetime)
    ):
        raise ProvenanceError("as_of must be a datetime.date")
    paths = None if known_paths is None else _prepare_known_paths(known_paths)
    commits = None if known_commits is None else _prepare_known_commits(known_commits)

    by_id: dict[str, Claim] = {}
    for claim in claims:
        if not isinstance(claim, Claim):
            raise ProvenanceError(f"expected Claim, got {type(claim).__name__}")
        if claim.claim_id in by_id:
            raise ProvenanceError(f"duplicate claim id: {claim.claim_id!r}")
        by_id[claim.claim_id] = claim

    verdicts = []
    for claim_id in sorted(by_id):
        valid: set[Citation] = set()
        issues: set[CitationIssue] = set()
        for raw in by_id[claim_id].citations:
            result = classify_citation(
                raw, known_paths=paths, known_commits=commits, as_of=as_of
            )
            if isinstance(result, Citation):
                valid.add(result)
            else:
                issues.add(result)
        verdicts.append(
            ClaimVerdict(claim_id, tuple(sorted(valid)), tuple(sorted(issues)))
        )
    return ProvenanceReport(tuple(verdicts))


def _is_bare_sha(text: str) -> bool:
    return bool(_HEX_RE.fullmatch(text)) and _sha_length_ok(len(text))


def _sha_length_ok(length: int) -> bool:
    return _SHORT_SHA_MIN <= length <= _SHA1_LEN or length == _SHA256_LEN


def _check_commit(
    raw: str, sha: str, known_commits: frozenset[str] | None
) -> Citation | CitationIssue:
    if not _HEX_RE.fullmatch(sha) or not _sha_length_ok(len(sha)):
        return CitationIssue(
            raw, "malformed_sha", "expected 7-40 or 64 hexadecimal characters"
        )
    sha = sha.lower()
    if known_commits is None:
        return Citation(KIND_COMMIT, sha, raw)
    matches = sorted(commit for commit in known_commits if commit.startswith(sha))
    if not matches:
        return CitationIssue(raw, "unknown_commit", f"no known commit matches {sha}")
    if len(matches) > 1:
        return CitationIssue(
            raw, "ambiguous_commit", f"{sha} matches {len(matches)} known commits"
        )
    return Citation(KIND_COMMIT, matches[0], raw)


def _check_decision(
    raw: str, body: str, as_of: date | None
) -> Citation | CitationIssue:
    match = _DECISION_RE.fullmatch(body)
    if match is None:
        return CitationIssue(
            raw, "malformed_decision", "expected decision:YYYY-MM-DD:<slug>"
        )
    date_text, slug = match.groups()
    try:
        decided = date.fromisoformat(date_text)
    except ValueError:
        return CitationIssue(raw, "invalid_date", f"{date_text} is not a calendar date")
    if as_of is not None and decided > as_of:
        return CitationIssue(
            raw, "future_decision", f"{date_text} is after {as_of.isoformat()}"
        )
    return Citation(KIND_DECISION, f"{date_text}:{slug}", raw)


def _check_path(
    raw: str, text: str, known_paths: frozenset[str] | None
) -> Citation | CitationIssue:
    path_or_issue = _normalize_source_path(raw, text)
    if isinstance(path_or_issue, CitationIssue):
        return path_or_issue
    if known_paths is not None and path_or_issue not in known_paths:
        return CitationIssue(raw, "unknown_path", f"{path_or_issue} is not a known file")
    return Citation(KIND_PATH, path_or_issue, raw)


def _normalize_source_path(raw: str, text: str) -> str | CitationIssue:
    if any(not char.isprintable() for char in text):
        return CitationIssue(raw, "invalid_path", "path contains control characters")
    posix = text.replace("\\", "/")
    if PurePosixPath(posix).is_absolute() or PureWindowsPath(text).drive:
        return CitationIssue(raw, "absolute_path", "path must be repository-relative")
    if any(char in _GLOB_CHARS for char in posix):
        return CitationIssue(raw, "glob_path", "path must name one file, not a pattern")
    if posix.endswith("/"):
        return CitationIssue(raw, "directory_path", "path must name a file")
    parts = [part for part in posix.split("/") if part not in ("", ".")]
    if ".." in parts:
        return CitationIssue(raw, "escapes_repo", "path must not contain '..'")
    if not parts:
        return CitationIssue(raw, "directory_path", "path must name a file")
    return "/".join(parts)


def _prepare_known_paths(known_paths: Iterable[str]) -> frozenset[str]:
    if isinstance(known_paths, str):
        raise ProvenanceError("known_paths must be a collection of strings")
    prepared = set()
    for path in known_paths:
        if not isinstance(path, str):
            raise ProvenanceError(
                f"known path must be a string, got {type(path).__name__}"
            )
        normalized = _normalize_source_path(path, path.strip())
        if isinstance(normalized, CitationIssue):
            raise ProvenanceError(f"invalid known path {path!r}: {normalized.detail}")
        prepared.add(normalized)
    return frozenset(prepared)


def _prepare_known_commits(known_commits: Iterable[str]) -> frozenset[str]:
    if isinstance(known_commits, str):
        raise ProvenanceError("known_commits must be a collection of strings")
    prepared = set()
    for commit in known_commits:
        if (
            not isinstance(commit, str)
            or not _HEX_RE.fullmatch(commit.strip())
            or len(commit.strip()) not in (_SHA1_LEN, _SHA256_LEN)
        ):
            raise ProvenanceError(f"known commit must be a full SHA: {commit!r}")
        prepared.add(commit.strip().lower())
    return frozenset(prepared)
