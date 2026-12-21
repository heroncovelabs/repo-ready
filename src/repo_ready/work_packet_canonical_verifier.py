"""Verify a Graded work packet offline against its canonical form.

A Graded work packet is the contract a private repo hands to a public repo
job::

    {
        "job_id": "job_0001",
        "policy_version": "graded-v0-shadow",
        "result": "Add a public repo changelog checker.",
        "criteria": [
            {"id": "C1", "must": true, "statement": "Checker is implemented."},
            {"id": "scope", "must": true, "statement": "Changes stay in scope."},
        ],
        "allowed_paths": ["src/checker.py", "tests/test_checker.py"],
        "expected_paths": ["src/checker.py", "tests/test_checker.py"],
        "immutable_paths": ["pyproject.toml"],
        "regression_commands": ["pytest -q"],
        "file_digests": {"src/checker.py": "<sha256 hex>"},
        "packet_sha256": "<sha256 hex of the canonical packet>",
    }

:func:`verify_work_packet` checks, in this order:

1. every required field is present with the right type;
2. criteria are well formed with unique ids, and a ``scope`` criterion with
   ``must: true`` is present;
3. ``allowed_paths`` and ``expected_paths`` hold the same set of valid,
   relative POSIX paths, without duplicates, and no allowed path is immutable;
4. ``file_digests`` are lowercase SHA-256 hex digests of allowed paths and,
   when ``file_contents`` is injected, match those contents;
5. ``packet_sha256`` is the SHA-256 of :func:`canonical_packet_bytes`.

Nothing is read from disk or the network.  Problems in the packet are
reported as :class:`PacketFinding` values in a deterministic order; only a
wrongly typed ``packet`` or ``file_contents`` argument raises ``TypeError``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "DIGEST_FIELD",
    "REQUIRED_FIELDS",
    "SCOPE_CRITERION_ID",
    "PacketFinding",
    "PacketReport",
    "canonical_packet_bytes",
    "compute_packet_digest",
    "verify_work_packet",
]

DIGEST_FIELD = "packet_sha256"
SCOPE_CRITERION_ID = "scope"
_TEXT_FIELDS = ("job_id", "policy_version", "result")
_PATH_LIST_FIELDS = ("allowed_paths", "expected_paths", "immutable_paths")
REQUIRED_FIELDS = (
    *_TEXT_FIELDS,
    "criteria",
    *_PATH_LIST_FIELDS,
    "regression_commands",
    "file_digests",
    DIGEST_FIELD,
)
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class PacketFinding:
    """A single problem found in a work packet."""

    code: str
    field: str
    message: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-ready view of the finding."""
        return {"code": self.code, "field": self.field, "message": self.message}


@dataclass(frozen=True)
class PacketReport:
    """The outcome of verifying one work packet."""

    findings: tuple[PacketFinding, ...]

    @property
    def ok(self) -> bool:
        """``True`` when the packet has no findings."""
        return not self.findings

    def codes(self) -> list[str]:
        """Return the finding codes in report order."""
        return [finding.code for finding in self.findings]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the report."""
        return {"ok": self.ok, "findings": [finding.to_dict() for finding in self.findings]}


def canonical_packet_bytes(packet: Mapping[str, object]) -> bytes:
    """Return the canonical UTF-8 JSON encoding of ``packet``.

    The ``packet_sha256`` field is excluded, keys are sorted and no
    insignificant whitespace is emitted.  Raises ``TypeError`` for a
    non-mapping or a value JSON cannot encode and ``ValueError`` for NaN or
    infinite floats.
    """
    if not isinstance(packet, Mapping):
        raise TypeError("packet must be a mapping")
    body = {key: value for key, value in packet.items() if key != DIGEST_FIELD}
    text = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return text.encode("utf-8")


def compute_packet_digest(packet: Mapping[str, object]) -> str:
    """Return the SHA-256 hex digest of :func:`canonical_packet_bytes`."""
    return hashlib.sha256(canonical_packet_bytes(packet)).hexdigest()


def verify_work_packet(
    packet: Mapping[str, object],
    file_contents: Mapping[str, bytes] | None = None,
) -> PacketReport:
    """Verify ``packet`` and return a :class:`PacketReport`.

    ``file_contents`` maps paths to file bytes; when given, every entry of
    ``file_digests`` must have contents whose SHA-256 matches.
    """
    if not isinstance(packet, Mapping):
        raise TypeError("packet must be a mapping")
    contents = _normalize_contents(file_contents)

    findings: list[PacketFinding] = []
    findings += _check_fields(packet)
    findings += _check_criteria(packet.get("criteria"))
    findings += _check_paths(packet)
    findings += _check_file_digests(packet, contents)
    findings += _check_packet_digest(packet)
    return PacketReport(findings=tuple(findings))


def _normalize_contents(file_contents: object) -> dict[str, bytes] | None:
    if file_contents is None:
        return None
    if not isinstance(file_contents, Mapping):
        raise TypeError("file_contents must be a mapping of path to bytes")
    contents: dict[str, bytes] = {}
    for path, data in file_contents.items():
        if not isinstance(path, str):
            raise TypeError("file_contents keys must be strings")
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError(f"file_contents[{path!r}] must be bytes")
        contents[path] = bytes(data)
    return contents


def _finding(code: str, field: str, message: str) -> PacketFinding:
    return PacketFinding(code=code, field=field, message=message)


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_text_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _check_fields(packet: Mapping[str, object]) -> list[PacketFinding]:
    findings: list[PacketFinding] = []
    for field in REQUIRED_FIELDS:
        if field not in packet:
            findings.append(_finding("missing_field", field, f"required field '{field}' is missing"))
            continue
        value = packet[field]
        if field in (*_TEXT_FIELDS, DIGEST_FIELD):
            valid, expected = _is_text(value), "a non-blank string"
        elif field == "criteria":
            valid, expected = isinstance(value, list), "a list"
        elif field == "file_digests":
            valid, expected = isinstance(value, Mapping), "a mapping"
        else:
            valid, expected = _is_text_list(value), "a list of strings"
        if not valid:
            findings.append(_finding("invalid_type", field, f"field '{field}' must be {expected}"))
    return findings


def _check_criteria(criteria: object) -> list[PacketFinding]:
    if not isinstance(criteria, list):
        return []
    findings: list[PacketFinding] = []
    seen: set[str] = set()
    scope: Mapping[str, object] | None = None
    for index, criterion in enumerate(criteria):
        where = f"criteria[{index}]"
        if not isinstance(criterion, Mapping):
            findings.append(_finding("invalid_criterion", where, f"{where} must be a mapping"))
            continue
        criterion_id = criterion.get("id")
        if (
            not _is_text(criterion_id)
            or not isinstance(criterion.get("must"), bool)
            or not _is_text(criterion.get("statement"))
        ):
            findings.append(
                _finding(
                    "invalid_criterion",
                    where,
                    f"{where} needs a non-blank 'id', a boolean 'must' and a non-blank 'statement'",
                )
            )
            continue
        assert isinstance(criterion_id, str)
        if criterion_id in seen:
            findings.append(
                _finding("duplicate_criterion_id", where, f"criterion id '{criterion_id}' is repeated")
            )
            continue
        seen.add(criterion_id)
        if criterion_id == SCOPE_CRITERION_ID:
            scope = criterion

    if scope is None:
        findings.append(
            _finding(
                "scope_criterion_missing",
                "criteria",
                f"a '{SCOPE_CRITERION_ID}' criterion is required",
            )
        )
    elif scope.get("must") is not True:
        findings.append(
            _finding(
                "scope_criterion_not_must",
                "criteria",
                f"the '{SCOPE_CRITERION_ID}' criterion must have 'must': true",
            )
        )
    return findings


def _path_problem(path: str) -> str | None:
    """Return why ``path`` is not a clean relative POSIX path, or ``None``."""
    if not path.strip():
        return "is blank"
    if path != path.strip():
        return "has surrounding whitespace"
    if "\\" in path:
        return "uses a backslash"
    if path.startswith("/"):
        return "is absolute"
    if any(part in ("", ".", "..") for part in path.split("/")):
        return "has an empty, '.' or '..' segment"
    return None


def _check_paths(packet: Mapping[str, object]) -> list[PacketFinding]:
    findings: list[PacketFinding] = []
    path_sets: dict[str, set[str]] = {}
    for field in _PATH_LIST_FIELDS:
        paths = packet.get(field)
        if not _is_text_list(paths):
            continue
        assert isinstance(paths, list)
        seen: set[str] = set()
        for path in paths:
            problem = _path_problem(path)
            if problem is not None:
                findings.append(_finding("invalid_path", field, f"path {path!r} {problem}"))
            elif path in seen:
                findings.append(_finding("duplicate_path", field, f"path '{path}' is repeated"))
            seen.add(path)
        path_sets[field] = seen

    allowed = path_sets.get("allowed_paths")
    expected = path_sets.get("expected_paths")
    immutable = path_sets.get("immutable_paths")
    if allowed is not None and expected is not None:
        for path in sorted(expected - allowed):
            findings.append(
                _finding(
                    "allowed_paths_mismatch",
                    "allowed_paths",
                    f"expected path '{path}' is missing from allowed_paths",
                )
            )
        for path in sorted(allowed - expected):
            findings.append(
                _finding(
                    "allowed_paths_mismatch",
                    "allowed_paths",
                    f"allowed path '{path}' is missing from expected_paths",
                )
            )
    if allowed is not None and immutable is not None:
        for path in sorted(allowed & immutable):
            findings.append(
                _finding(
                    "immutable_path_allowed",
                    "allowed_paths",
                    f"immutable path '{path}' must not be allowed",
                )
            )
    return findings


def _check_file_digests(
    packet: Mapping[str, object], contents: dict[str, bytes] | None
) -> list[PacketFinding]:
    digests = packet.get("file_digests")
    if not isinstance(digests, Mapping):
        return []
    allowed_paths = packet.get("allowed_paths")
    allowed = set(allowed_paths) if _is_text_list(allowed_paths) else None
    findings: list[PacketFinding] = []
    for path in sorted(digests, key=str):
        digest = digests[path]
        where = f"file_digests[{path!r}]"
        if not isinstance(path, str) or _path_problem(path) is not None:
            findings.append(_finding("invalid_path", "file_digests", f"digest path {path!r} is invalid"))
            continue
        if allowed is not None and path not in allowed:
            findings.append(
                _finding("digest_path_not_allowed", where, f"'{path}' is not in allowed_paths")
            )
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            findings.append(
                _finding("invalid_digest", where, "digest must be 64 lowercase hex characters")
            )
            continue
        if contents is None:
            continue
        if path not in contents:
            findings.append(_finding("content_missing", where, f"no contents supplied for '{path}'"))
        elif hashlib.sha256(contents[path]).hexdigest() != digest:
            findings.append(
                _finding("digest_mismatch", where, f"SHA-256 of '{path}' does not match")
            )
    return findings


def _check_packet_digest(packet: Mapping[str, object]) -> list[PacketFinding]:
    declared = packet.get(DIGEST_FIELD)
    if not isinstance(declared, str) or not declared.strip():
        return []
    if not _SHA256_RE.fullmatch(declared):
        return [
            _finding("invalid_digest", DIGEST_FIELD, "digest must be 64 lowercase hex characters")
        ]
    try:
        actual = compute_packet_digest(packet)
    except (TypeError, ValueError) as error:
        return [_finding("not_canonical", DIGEST_FIELD, f"packet is not JSON-encodable: {error}")]
    if actual != declared:
        return [
            _finding(
                "packet_digest_mismatch",
                DIGEST_FIELD,
                "packet_sha256 does not match the canonical packet digest",
            )
        ]
    return []
