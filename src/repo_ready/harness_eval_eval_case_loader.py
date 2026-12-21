"""Load and validate deterministic coding eval suites from JSONL manifests.

A manifest is UTF-8 JSON Lines: one eval case object per line, blank lines
ignored. Every case has these required fields:

``schema_version``
    The integer ``1``.
``case_id``
    1-128 ASCII letters, digits, ``.``, ``_`` or ``-``, starting with a letter
    or digit. IDs must be unique within a suite, ignoring letter case.
``prompt``
    Non-blank task text.
``repo_visibility``
    ``"public repo"`` or ``"private repo"``.
``verify_command``
    Non-empty argv array of strings; the program name must not be blank.

Optional fields:

``allowed_paths`` / ``immutable_paths``
    Arrays of unique, normalised, repository-relative POSIX paths. The same
    path may not appear in both. An empty ``allowed_paths`` means no
    restriction.
``timeout_seconds``
    Integer from 1 to 3600, default 600.
``tags``
    Array of unique, non-blank strings.

Validation is strict: unknown fields, duplicate JSON keys, ``NaN`` or
``Infinity``, wrong types (no coercion) and empty suites are all rejected.
Every problem is collected and reported as ``source:line: message``; a suite is
only returned when there are none, so a partially valid suite is never used.

Loading never runs a verify command. Cases are ordered by ``case_id`` and
:attr:`EvalSuite.digest` depends only on the validated content, not on line
order, key order or whitespace. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

SCHEMA_VERSION = 1
REPO_VISIBILITIES: tuple[str, ...] = ("public repo", "private repo")
DEFAULT_TIMEOUT_SECONDS = 600
MAX_TIMEOUT_SECONDS = 3600

REQUIRED_FIELDS = frozenset(
    {"schema_version", "case_id", "prompt", "repo_visibility", "verify_command"}
)
OPTIONAL_FIELDS = frozenset({"allowed_paths", "immutable_paths", "timeout_seconds", "tags"})

_CASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


@dataclass(frozen=True)
class EvalCase:
    """One validated eval case."""

    case_id: str
    prompt: str
    repo_visibility: str
    verify_command: tuple[str, ...]
    allowed_paths: tuple[str, ...] = ()
    immutable_paths: tuple[str, ...] = ()
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalSuite:
    """A validated suite; ``cases`` are sorted by ``case_id``."""

    cases: tuple[EvalCase, ...]

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of the canonical JSON form of all cases."""
        canonical = json.dumps(
            [asdict(case) for case in self.cases], sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("ascii")).hexdigest()


class SuiteValidationError(ValueError):
    """A manifest was rejected; ``errors`` lists every problem found."""

    def __init__(self, errors: tuple[str, ...]) -> None:
        super().__init__("\n".join(errors))
        self.errors = errors


def parse_suite(text: str, source: str = "<string>") -> EvalSuite:
    """Parse and validate manifest text, raising :class:`SuiteValidationError`."""
    cases: list[EvalCase] = []
    errors: list[str] = []
    first_lines: dict[str, int] = {}
    records = 0
    # Split on "\n" only: U+2028 and similar are legal inside JSON strings.
    for line_no, line in enumerate(text.split("\n"), start=1):
        if not line.strip(" \t\r"):
            continue
        records += 1
        where = f"{source}:{line_no}"
        try:
            record = json.loads(
                line, object_pairs_hook=_unique_object, parse_constant=_reject_constant
            )
        except json.JSONDecodeError as exc:
            errors.append(f"{where}: invalid JSON: {exc.msg}")
            continue
        except RecursionError:
            errors.append(f"{where}: invalid JSON: nesting is too deep")
            continue
        except ValueError as exc:
            errors.append(f"{where}: invalid JSON: {exc}")
            continue
        if not isinstance(record, dict):
            errors.append(f"{where}: record must be a JSON object")
            continue

        case, problems = _validate(record)
        errors.extend(f"{where}: {problem}" for problem in problems)

        case_id = record.get("case_id")
        if isinstance(case_id, str) and _CASE_ID.fullmatch(case_id):
            first = first_lines.setdefault(case_id.lower(), line_no)
            if first != line_no:
                errors.append(f"{where}: duplicate case_id {case_id!r} (first on line {first})")
        if case is not None:
            cases.append(case)

    if not records:
        errors.append(f"{source}: suite contains no cases")
    if errors:
        raise SuiteValidationError(tuple(errors))
    return EvalSuite(tuple(sorted(cases, key=lambda case: case.case_id)))


def load_suite(path: str | Path) -> EvalSuite:
    """Read a JSONL manifest file and validate it.

    Errors name the file without its directory, so they carry no host paths.
    Unreadable files and invalid UTF-8 raise :class:`SuiteValidationError`.
    """
    path = Path(path)
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SuiteValidationError((f"{path.name}: not valid UTF-8",)) from exc
    except OSError as exc:
        raise SuiteValidationError((f"{path.name}: cannot read manifest",)) from exc
    return parse_suite(text, source=path.name)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> object:
    raise ValueError(f"non-standard constant {name}")


def _is_text(value: object) -> bool:
    """A string without NUL characters or unpaired surrogates."""
    return isinstance(value, str) and not any(
        char == "\0" or "\ud800" <= char <= "\udfff" for char in value
    )


def _is_label(value: str) -> bool:
    return bool(value.strip())


def _is_repo_path(value: str) -> bool:
    return (
        "\\" not in value
        and not re.match(r"[A-Za-z]:", value)
        and all(part not in ("", ".", "..") for part in value.split("/"))
    )


def _validate(record: dict[str, object]) -> tuple[EvalCase | None, list[str]]:
    """Check one record; return a case only when it has no problems."""
    problems = [f"missing field {name!r}" for name in sorted(REQUIRED_FIELDS - record.keys())]
    problems += [
        f"unknown field {name!r}"
        for name in sorted(record.keys() - REQUIRED_FIELDS - OPTIONAL_FIELDS)
    ]

    def check(name: str, valid: Callable[[object], bool], expected: str) -> None:
        if name in record and not valid(record[name]):
            problems.append(f"field {name!r} must be {expected}")

    def unique_strings(valid: Callable[[str], bool]) -> Callable[[object], bool]:
        return lambda value: (
            isinstance(value, list)
            and all(_is_text(item) and valid(item) for item in value)
            and len(set(value)) == len(value)
        )

    # type() rather than isinstance(): booleans and floats are not integers here.
    check(
        "schema_version",
        lambda v: type(v) is int and v == SCHEMA_VERSION,
        f"the integer {SCHEMA_VERSION}",
    )
    check(
        "case_id",
        lambda v: isinstance(v, str) and _CASE_ID.fullmatch(v) is not None,
        "1-128 characters of A-Z, a-z, 0-9, '.', '_' or '-', starting with a letter or digit",
    )
    check("prompt", lambda v: _is_text(v) and _is_label(v), "a non-blank string")
    check(
        "repo_visibility",
        lambda v: v in REPO_VISIBILITIES,
        " or ".join(repr(v) for v in REPO_VISIBILITIES),
    )
    check(
        "verify_command",
        lambda v: isinstance(v, list)
        and bool(v)
        and all(_is_text(item) for item in v)
        and _is_label(v[0]),
        "a non-empty array of strings with a non-blank program name",
    )
    for name in ("allowed_paths", "immutable_paths"):
        check(
            name,
            unique_strings(_is_repo_path),
            "an array of unique, normalised, repository-relative POSIX paths",
        )
    check(
        "timeout_seconds",
        lambda v: type(v) is int and 1 <= v <= MAX_TIMEOUT_SECONDS,
        f"an integer from 1 to {MAX_TIMEOUT_SECONDS}",
    )
    check("tags", unique_strings(_is_label), "an array of unique, non-blank strings")

    if problems:
        return None, problems

    allowed = tuple(record.get("allowed_paths", ()))
    immutable = tuple(record.get("immutable_paths", ()))
    overlap = sorted(set(allowed) & set(immutable))
    if overlap:
        return None, [f"paths both allowed and immutable: {', '.join(map(repr, overlap))}"]

    case = EvalCase(
        case_id=record["case_id"],
        prompt=record["prompt"],
        repo_visibility=record["repo_visibility"],
        verify_command=tuple(record["verify_command"]),
        # Path and tag order carries no meaning; sort for a stable digest.
        allowed_paths=tuple(sorted(allowed)),
        immutable_paths=tuple(sorted(immutable)),
        timeout_seconds=record.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS),
        tags=tuple(sorted(record.get("tags", ()))),
    )
    return case, []
