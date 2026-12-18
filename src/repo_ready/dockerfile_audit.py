"""Audit the text of a Dockerfile for common container hardening problems.

Five checks are made, each reported with a ``pass``, ``warn`` or ``fail`` status:

- ``latest_tag``: a ``FROM`` base image using the ``latest`` tag explicitly or
  implicitly (no tag and no digest) fails; an image named through a build
  argument (``$VAR``) cannot be checked and warns. ``scratch`` and references
  to earlier build stages are skipped;
- ``non_root_user``: the final build stage has no ``USER`` directive (warn) or
  its last ``USER`` is ``root``/``0`` (fail);
- ``curl_pipe_shell``: a ``RUN`` that pipes ``curl`` or ``wget`` output into a
  shell (fail);
- ``remote_add``: an ``ADD`` whose source is an ``http(s)://`` URL (fail);
- ``healthcheck``: no ``HEALTHCHECK`` instruction, or only
  ``HEALTHCHECK NONE`` (warn).

Instructions may span lines with a trailing backslash; comment and blank lines
inside a continuation are ignored, as Docker does. Only the Python standard
library is used and results are fully deterministic.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator

__all__ = ["CHECKS", "FAIL", "PASS", "WARN", "audit_dockerfile", "parse_instructions"]

PASS = "pass"
WARN = "warn"
FAIL = "fail"

# Check identifiers in the order their findings are reported.
CHECKS = ("latest_tag", "non_root_user", "curl_pipe_shell", "remote_add", "healthcheck")

_STATUS_RANK = {PASS: 0, WARN: 1, FAIL: 2}

_ROOT_USERS = frozenset({"root", "0"})

_CURL_PIPE_SHELL = re.compile(
    r"\b(?:curl|wget)\b[^|]*\|\s*(?:sudo\s+(?:-\S+\s+)*)?(?:\S*/)?(?:sh|bash|zsh|ash|dash|ksh)\b"
)
_REMOTE_URL = re.compile(r"^https?://", re.IGNORECASE)


def _logical_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(first_line_number, joined_text)`` per instruction, folding ``\\`` continuations."""
    start = 0
    parts: list[str] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not parts:
            start = number
        if stripped.endswith("\\"):
            parts.append(stripped[:-1].strip())
            continue
        parts.append(stripped)
        yield start, " ".join(part for part in parts if part)
        parts = []
    if parts:
        yield start, " ".join(part for part in parts if part)


def parse_instructions(text: str) -> list[dict]:
    """Return ``{"instruction", "args", "line"}`` per Dockerfile instruction in file order.

    ``instruction`` is upper-cased, ``args`` is the rest of the logical line
    with continuations joined by single spaces and ``line`` is the 1-based
    line the instruction starts on.
    """
    instructions = []
    for line, content in _logical_lines(text):
        keyword, _, args = content.partition(" ")
        instructions.append({"instruction": keyword.upper(), "args": args.strip(), "line": line})
    return instructions


def _finding(check: str, status: str, line: int | None, message: str) -> dict:
    return {"check": check, "status": status, "line": line, "message": message}


def _without_flags(tokens: list[str]) -> list[str]:
    return [token for token in tokens if not token.startswith("--")]


def _check_base_images(instructions: list[dict]) -> list[dict]:
    findings = []
    stages: set[str] = set()
    for item in instructions:
        if item["instruction"] != "FROM":
            continue
        tokens = _without_flags(item["args"].split())
        if not tokens:
            continue
        image = tokens[0]
        known_stage = image.lower() in stages
        if len(tokens) >= 3 and tokens[1].lower() == "as":
            stages.add(tokens[2].lower())
        if image.lower() == "scratch" or known_stage:
            continue
        if "$" in image:
            findings.append(
                _finding("latest_tag", WARN, item["line"], f"base image {image} is set by a build argument")
            )
            continue
        name, _, digest = image.partition("@")
        tag = name.rsplit("/", 1)[-1].partition(":")[2]
        if not digest and tag in ("", "latest"):
            findings.append(_finding("latest_tag", FAIL, item["line"], f"base image {image} uses the latest tag"))
    return findings


def _check_user(instructions: list[dict]) -> list[dict]:
    final_stage: list[dict] = []
    for item in instructions:
        if item["instruction"] == "FROM":
            final_stage = []
        elif item["instruction"] == "USER":
            final_stage.append(item)
    if not final_stage:
        return [_finding("non_root_user", WARN, None, "final stage has no USER directive and runs as root")]
    last = final_stage[-1]
    user = last["args"].split(":", 1)[0].strip().lower()
    if not user or user in _ROOT_USERS:
        return [_finding("non_root_user", FAIL, last["line"], f"final stage runs as root (USER {last['args']})")]
    return []


def _check_curl_pipe(instructions: list[dict]) -> list[dict]:
    return [
        _finding("curl_pipe_shell", FAIL, item["line"], "RUN pipes a downloaded script into a shell")
        for item in instructions
        if item["instruction"] == "RUN" and _CURL_PIPE_SHELL.search(item["args"])
    ]


def _add_sources(args: str) -> list[str]:
    if args.startswith("["):
        try:
            values = json.loads(args)
        except ValueError:
            values = None
        if isinstance(values, list) and all(isinstance(value, str) for value in values):
            return values[:-1]
    return _without_flags(args.split())[:-1]


def _check_remote_add(instructions: list[dict]) -> list[dict]:
    findings = []
    for item in instructions:
        if item["instruction"] != "ADD":
            continue
        for source in _add_sources(item["args"]):
            if _REMOTE_URL.match(source):
                findings.append(_finding("remote_add", FAIL, item["line"], f"ADD fetches remote URL {source}"))
    return findings


def _check_healthcheck(instructions: list[dict]) -> list[dict]:
    checks = [item for item in instructions if item["instruction"] == "HEALTHCHECK"]
    if not checks:
        return [_finding("healthcheck", WARN, None, "no HEALTHCHECK instruction")]
    last = checks[-1]
    if last["args"].upper() == "NONE":
        return [_finding("healthcheck", WARN, last["line"], "HEALTHCHECK is disabled with NONE")]
    return []


_CHECKERS = {
    "latest_tag": _check_base_images,
    "non_root_user": _check_user,
    "curl_pipe_shell": _check_curl_pipe,
    "remote_add": _check_remote_add,
    "healthcheck": _check_healthcheck,
}


def audit_dockerfile(text: str) -> dict:
    """Audit Dockerfile ``text``.

    Returns a dict with:

    - ``findings``: ``{"check", "status", "line", "message"}`` in ``CHECKS``
      order then line order; a check with no problem contributes one ``pass``
      finding with ``line`` ``None``
    - ``summary``: count of findings per status, ``{"pass", "warn", "fail"}``
    - ``status``: the worst status among the findings
    """
    instructions = parse_instructions(text)
    findings = []
    for check in CHECKS:
        problems = _CHECKERS[check](instructions)
        findings.extend(problems or [_finding(check, PASS, None, "no problems found")])

    summary = {status: sum(1 for f in findings if f["status"] == status) for status in (PASS, WARN, FAIL)}
    return {
        "findings": findings,
        "summary": summary,
        "status": max((f["status"] for f in findings), key=_STATUS_RANK.__getitem__),
    }
