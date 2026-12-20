"""Scan CI workflow YAML for plaintext secret exposure patterns.

:func:`scanWorkflowSecretExposure` scans the text of one workflow file and
reports each exposure with one rule:

- ``plaintext_token`` (error): a ``run`` script holds a literal credential,
  either a well-known token format (GitHub, AWS, Slack, GitLab) or an
  unquoted literal assigned to a secret-like variable or flag
  (``API_TOKEN=abc123``, ``--password hunter2``);
- ``echo_secret`` (error): a ``run`` script prints a secret to the job log
  with ``echo`` or ``printf``, either an env var mapped from ``secrets.*`` or
  a ``${{ secrets.* }}`` expression. Output piped into another command
  (``echo "$TOKEN" | docker login --password-stdin``) or redirected to a
  file is not logged and is skipped;
- ``pull_request_target_secret`` (error): the workflow is triggered by
  ``pull_request_target`` (which runs with secrets for untrusted forks) and
  references a secret or passes ``secrets: inherit``;
- ``secret_in_run`` (warning): a ``${{ secrets.* }}`` expression is expanded
  directly into a ``run`` script instead of going through ``env``.

Evidence is the offending line with every literal credential masked, so
findings never repeat a plaintext value. YAML is scanned line by line rather
than parsed: block (``|``/``>``) and single-line ``run`` values are handled,
and comment lines are ignored. Only the Python standard library is used and
findings are sorted by severity, line, rule and secret, so results are fully
deterministic.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

__all__ = ["RULES", "SEVERITIES", "SecretExposureFinding", "scanWorkflowSecretExposure"]

ERROR = "error"
WARNING = "warning"

# Severities from most to least severe; findings are reported in this order.
SEVERITIES = (ERROR, WARNING)

# Rule identifiers in the order findings of equal severity on one line are reported.
RULES = ("plaintext_token", "echo_secret", "pull_request_target_secret", "secret_in_run")

_SEVERITY_ORDER = {severity: index for index, severity in enumerate(SEVERITIES)}
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_ON_KEY = re.compile(r"""^(?:on|"on"|'on')\s*:(?P<value>.*)$""")
_PULL_REQUEST_TARGET = re.compile(r"\bpull_request_target\b")
_RUN_KEY = re.compile(r"^(?P<prefix>\s*(?:-\s+)?)run\s*:\s*(?P<value>.*)$")
_BLOCK_SCALAR = re.compile(r"[|>][+-]?\d*\s*(?:#.*)?")
_SECRET_ENV = re.compile(r"""^\s*(?:-\s+)?(?P<name>[A-Za-z_]\w*)\s*:\s*['"]?\$\{\{\s*secrets\.""")
_SECRET_EXPR = re.compile(r"\$\{\{\s*secrets\.(?P<name>[A-Za-z_][\w-]*)\s*\}\}")
_SECRET_REF = re.compile(r"\bsecrets\.(?P<name>[A-Za-z_][\w-]*)")
_SECRETS_INHERIT = re.compile(r"^\s*secrets\s*:\s*inherit\b")
_SHELL_VAR = re.compile(r"\$(?:\{(?P<braced>[A-Za-z_]\w*)[^}]*\}|(?P<bare>[A-Za-z_]\w*))")
_ECHO = re.compile(r"(?<![\w./-])(?:echo|printf)\b(?P<args>[^;&|>]*)")
_KNOWN_TOKEN = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9]{36}|github_pat_\w{22,}|AKIA[0-9A-Z]{16}"
    r"|xox[abposr]-[A-Za-z0-9-]{10,}|glpat-[\w-]{20,})"
)
_UNQUOTED_ASSIGNMENT = re.compile(
    r"(?i)(?:\b\w*(?:password|passwd|token|secret|api_?key|access_?key)\w*\s*="
    r"|--(?:password|token|secret|api-key)(?:=|\s+))"
    r"""(?P<value>[^\s'"$`;&|]{6,})"""
)


@dataclass(frozen=True)
class SecretExposureFinding:
    """One secret exposure: ``line`` is 1-based and ``evidence`` is masked."""

    line: int
    rule: str
    severity: str
    secret: str
    evidence: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _mask(value: str) -> str:
    """Hide a credential, keeping a short prefix only when it is long enough."""
    return value[:4] + "****" if len(value) > 8 else "****"


def _literal_tokens(text: str) -> list[tuple[int, int]]:
    """Return the sorted, non-overlapping spans of literal credentials in ``text``."""
    spans = [match.span() for match in _KNOWN_TOKEN.finditer(text)]
    spans += [match.span("value") for match in _UNQUOTED_ASSIGNMENT.finditer(text)]
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _masked(text: str) -> str:
    """Return ``text`` stripped, with every literal credential masked."""
    for start, end in reversed(_literal_tokens(text)):
        text = text[:start] + _mask(text[start:end]) + text[end:]
    return text.strip()


def _is_comment(content: str) -> bool:
    return content.lstrip().startswith("#")


def _triggers_pull_request_target(lines: list[str]) -> bool:
    for index, content in enumerate(lines):
        match = _ON_KEY.match(content)
        if not match:
            continue
        block = [match.group("value")]
        for following in lines[index + 1 :]:
            if following[:1] not in ("", " ", "\t", "#"):
                break
            if not _is_comment(following):
                block.append(following)
        return any(_PULL_REQUEST_TARGET.search(part.split("#", 1)[0]) for part in block)
    return False


def _run_lines(lines: list[str]) -> list[tuple[int, str]]:
    """Return ``(line number, script text)`` for every non-comment ``run`` script line."""
    scripts = []
    index = 0
    while index < len(lines):
        match = _RUN_KEY.match(lines[index])
        index += 1
        if not match:
            continue
        value = match.group("value").strip()
        if not _BLOCK_SCALAR.fullmatch(value):
            if value:
                scripts.append((index, value))
            continue
        key_indent = len(match.group("prefix"))
        while index < len(lines):
            content = lines[index]
            if content.strip() and len(content) - len(content.lstrip()) <= key_indent:
                break
            index += 1
            if content.strip() and not _is_comment(content):
                scripts.append((index, content))
    return scripts


def _secret_env_names(lines: list[str]) -> set[str]:
    return {match.group("name") for match in map(_SECRET_ENV.match, lines) if match}


def _echoed_secrets(script: str, secret_env: set[str]) -> list[str]:
    """Return the secrets that an ``echo``/``printf`` in ``script`` prints to the log."""
    echoed = []
    for match in _ECHO.finditer(script):
        sink = script[match.end() :]
        if (sink.startswith("|") and not sink.startswith("||")) or (sink.startswith(">") and not sink.startswith(">&")):
            continue
        args = match.group("args")
        echoed += [f"secrets.{expr.group('name')}" for expr in _SECRET_EXPR.finditer(args)]
        for var in _SHELL_VAR.finditer(args):
            name = var.group("braced") or var.group("bare")
            if name in secret_env:
                echoed.append(name)
    return echoed


def _scan_script(line: int, script: str, secret_env: set[str]) -> list[SecretExposureFinding]:
    evidence = _masked(script)
    findings = [
        SecretExposureFinding(
            line, "plaintext_token", ERROR, _mask(script[start:end]), evidence,
            "run script contains a plaintext credential; store it in secrets and pass it via env",
        )
        for start, end in _literal_tokens(script)
    ]
    findings += [
        SecretExposureFinding(
            line, "echo_secret", ERROR, name, evidence, f"run script prints {name} to the job log",
        )
        for name in _echoed_secrets(script, secret_env)
    ]
    findings += [
        SecretExposureFinding(
            line, "secret_in_run", WARNING, f"secrets.{match.group('name')}", evidence,
            f"secrets.{match.group('name')} is expanded directly into a run script; pass it via env",
        )
        for match in _SECRET_EXPR.finditer(script)
    ]
    return findings


def _scan_pull_request_target(lines: list[str]) -> list[SecretExposureFinding]:
    findings = []
    for number, content in enumerate(lines, start=1):
        if _is_comment(content):
            continue
        names = [f"secrets.{match.group('name')}" for match in _SECRET_REF.finditer(content)]
        if _SECRETS_INHERIT.match(content):
            names.append("secrets: inherit")
        findings += [
            SecretExposureFinding(
                number, "pull_request_target_secret", ERROR, name, _masked(content),
                f"{name} is exposed to untrusted code in a pull_request_target workflow",
            )
            for name in names
        ]
    return findings


def scanWorkflowSecretExposure(workflow_text: str) -> list[SecretExposureFinding]:
    """Scan the workflow ``workflow_text`` for plaintext secret exposure.

    Returns de-duplicated :class:`SecretExposureFinding` records sorted by
    ``SEVERITIES`` order, line, ``RULES`` order and secret.

    Raises:
        TypeError: When ``workflow_text`` is not a string.
    """
    if not isinstance(workflow_text, str):
        raise TypeError("workflow_text must be a string")
    lines = workflow_text.splitlines()
    secret_env = _secret_env_names(lines)
    findings: set[SecretExposureFinding] = set()
    for line, script in _run_lines(lines):
        findings.update(_scan_script(line, script, secret_env))
    if _triggers_pull_request_target(lines):
        findings.update(_scan_pull_request_target(lines))
    return sorted(findings, key=lambda f: (_SEVERITY_ORDER[f.severity], f.line, _RULE_ORDER[f.rule], f.secret))
