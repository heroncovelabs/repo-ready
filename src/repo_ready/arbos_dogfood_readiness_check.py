"""Offline dogfood readiness checklist for the Bot Bridge.

``evaluate_dogfood_readiness`` takes an already-loaded configuration mapping
and reports every problem that should block a dogfood run, grouped into four
checks:

- ``visibility``: the repository is declared as either ``"public repo"`` or
  ``"private repo"``;
- ``openapi``: the Bot Bridge OpenAPI document is a 3.x spec with a title and
  version, lists at least one reachable server (``https``, or plain ``http``
  only for a loopback host), declares an API key or bearer security scheme,
  and defines every required reachability operation with a ``200`` response.
  For a private repo each required operation must also be secured;
- ``api_key``: the scoped API key has the form ``ormk_<scope>_<secret>``,
  where ``<scope>`` is a least-privilege scope (``read`` or ``submit``) and
  ``<secret>`` is exactly 32 ASCII letters or digits;
- ``spend``: the spend-ceiling guardrails declare a positive monthly ceiling,
  a positive per-job ceiling no larger than it, an alert threshold below 100
  percent, an enabled hard stop, and spend to date below the ceiling.

Nothing touches the network or the file system.  Issues are sorted, so
identical inputs always yield identical reports, and messages never echo the
API key.  Amounts are parsed as
:class:`~decimal.Decimal`; floats are rejected to keep arithmetic exact.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "CHECKS",
    "REQUIRED_OPERATIONS",
    "VISIBILITIES",
    "DogfoodIssue",
    "DogfoodReport",
    "evaluate_dogfood_readiness",
    "render_checklist",
]

CHECKS: tuple[str, ...] = ("visibility", "openapi", "api_key", "spend")
VISIBILITIES: tuple[str, ...] = ("public repo", "private repo")
REQUIRED_OPERATIONS: tuple[tuple[str, str], ...] = (("get", "/health"),)
KEY_PREFIX = "ormk"
DOGFOOD_SCOPES: tuple[str, ...] = ("read", "submit")
KNOWN_SCOPES: tuple[str, ...] = ("read", "submit", "admin")
SIGNATURE = "The Ormas team"

_KEY = re.compile(r"^([a-z]+)_([a-z]+)_([A-Za-z0-9]+)$")
_SECRET_LENGTH = 32
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_HTTP_METHODS = frozenset({"get", "put", "post", "delete", "options", "head", "patch", "trace"})

# Records one issue as ``problem(field, message)`` for the check being run.
_Problem = Callable[[str, str], None]


@dataclass(frozen=True, order=True)
class DogfoodIssue:
    """One problem that blocks the dogfood run."""

    check: str
    field: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"check": self.check, "field": self.field, "message": self.message}


@dataclass(frozen=True)
class DogfoodReport:
    """Outcome of :func:`evaluate_dogfood_readiness`."""

    visibility: str | None
    issues: tuple[DogfoodIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    def failed_checks(self) -> list[str]:
        """Names of checks with at least one issue, in :data:`CHECKS` order."""
        failed = {issue.check for issue in self.issues}
        return [name for name in CHECKS if name in failed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "visibility": self.visibility,
            "failed_checks": self.failed_checks(),
            "issues": [issue.to_dict() for issue in self.issues],
        }


def evaluate_dogfood_readiness(
    config: Mapping[str, Any],
    required_operations: Sequence[tuple[str, str]] = REQUIRED_OPERATIONS,
) -> DogfoodReport:
    """Evaluate ``config`` and return a :class:`DogfoodReport`.

    ``config`` holds ``visibility``, ``openapi`` (the parsed OpenAPI
    document), ``api_key`` and ``spend``.  ``required_operations`` lists the
    ``(method, path)`` pairs the Bot Bridge must expose.  Raises
    :class:`TypeError` when ``config`` is not a mapping and
    :class:`ValueError` when a required operation is malformed.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    operations = _normalise_operations(required_operations)

    issues: list[DogfoodIssue] = []
    visibility = config.get("visibility")
    if visibility not in VISIBILITIES:
        issues.append(DogfoodIssue("visibility", "visibility", 'must be "public repo" or "private repo"'))
        visibility = None
    _check_openapi(config.get("openapi"), operations, visibility == "private repo", issues)
    _check_api_key(config.get("api_key"), issues)
    _check_spend(config.get("spend"), issues)
    return DogfoodReport(visibility=visibility, issues=tuple(sorted(set(issues))))


def render_checklist(report: DogfoodReport) -> str:
    """Render ``report`` as a Markdown checklist signed by the Ormas team."""
    visibility = report.visibility or "unknown visibility"
    lines = [f"# Graded dogfood readiness checklist ({visibility})", ""]
    failed = set(report.failed_checks())
    for name in CHECKS:
        lines.append(f"- [{' ' if name in failed else 'x'}] {name}")
        for issue in report.issues:
            if issue.check == name:
                lines.append(f"  - `{issue.field}`: {issue.message}")
    verdict = "Ready for dogfood." if report.ok else "Not ready for dogfood."
    lines.extend(["", verdict, "", f"-- {SIGNATURE}", ""])
    return "\n".join(lines)


def _normalise_operations(operations: Sequence[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    normalised = []
    for operation in operations:
        if not (isinstance(operation, tuple) and len(operation) == 2):
            raise ValueError("each required operation must be a (method, path) tuple")
        method, path = operation
        if not isinstance(method, str) or method.lower() not in _HTTP_METHODS:
            raise ValueError(f"unknown HTTP method {method!r}")
        if not isinstance(path, str) or not path.startswith("/"):
            raise ValueError(f"operation path {path!r} must start with '/'")
        normalised.append((method.lower(), path))
    return tuple(normalised)


def _check_openapi(
    spec: object,
    operations: tuple[tuple[str, str], ...],
    private: bool,
    issues: list[DogfoodIssue],
) -> None:
    def problem(field: str, message: str) -> None:
        issues.append(DogfoodIssue("openapi", field, message))

    if not isinstance(spec, Mapping):
        problem("openapi", "spec is missing or not a mapping")
        return

    version = spec.get("openapi")
    if not isinstance(version, str) or not re.match(r"^3\.\d+\.\d+$", version):
        problem("openapi.openapi", "must be an OpenAPI 3.x version string")

    info = spec.get("info")
    info = info if isinstance(info, Mapping) else {}
    for key in ("title", "version"):
        value = info.get(key)
        if not isinstance(value, str) or not value.strip():
            problem(f"openapi.info.{key}", "is missing")

    _check_servers(spec.get("servers"), problem)

    components = spec.get("components")
    schemes = components.get("securitySchemes") if isinstance(components, Mapping) else None
    scheme_names = set()
    if isinstance(schemes, Mapping):
        scheme_names = {name for name, scheme in schemes.items() if _is_key_scheme(scheme)}
    if not scheme_names:
        problem("openapi.components.securitySchemes", "declares no API key or bearer scheme")

    global_security = spec.get("security")
    paths = spec.get("paths")
    paths = paths if isinstance(paths, Mapping) else {}
    for method, path in operations:
        field = f"openapi.paths.{path}.{method}"
        item = paths.get(path)
        operation = item.get(method) if isinstance(item, Mapping) else None
        if not isinstance(operation, Mapping):
            problem(field, "required operation is not defined")
            continue
        responses = operation.get("responses")
        if not isinstance(responses, Mapping) or "200" not in {str(code) for code in responses}:
            problem(field, "does not declare a 200 response")
        security = operation.get("security", global_security)
        if private and not _is_secured(security, scheme_names):
            problem(field, "must require an API key or bearer scheme in a private repo")


def _check_servers(servers: object, problem: _Problem) -> None:
    if not isinstance(servers, list) or not servers:
        problem("openapi.servers", "lists no servers")
        return
    for index, server in enumerate(servers):
        field = f"openapi.servers[{index}].url"
        url = server.get("url") if isinstance(server, Mapping) else None
        if not isinstance(url, str):
            problem(field, "is missing")
            continue
        parts = urlsplit(url)
        host = parts.hostname or ""
        if not host:
            problem(field, "has no host")
        elif parts.scheme == "http" and host not in _LOOPBACK_HOSTS:
            problem(field, "uses plain http for a non-loopback host")
        elif parts.scheme not in ("http", "https"):
            problem(field, "must use https")


def _is_key_scheme(scheme: object) -> bool:
    if not isinstance(scheme, Mapping):
        return False
    if scheme.get("type") == "apiKey":
        return isinstance(scheme.get("name"), str) and scheme.get("in") in ("header", "query", "cookie")
    return scheme.get("type") == "http" and str(scheme.get("scheme", "")).lower() == "bearer"


def _is_secured(security: object, scheme_names: set[str]) -> bool:
    # Every alternative must name a known scheme; an empty alternative ({})
    # means anonymous access is allowed.
    if not isinstance(security, list) or not security:
        return False
    return all(
        isinstance(requirement, Mapping) and requirement and set(requirement) <= scheme_names
        for requirement in security
    )


def _check_api_key(key: object, issues: list[DogfoodIssue]) -> None:
    def problem(message: str) -> None:
        issues.append(DogfoodIssue("api_key", "api_key", message))

    if not isinstance(key, str) or not key:
        problem("is missing")
        return
    if key != key.strip():
        problem("has surrounding whitespace")
        return
    match = _KEY.match(key)
    if match is None:
        problem(f"must have the form {KEY_PREFIX}_<scope>_<secret>")
        return
    prefix, scope, secret = match.groups()
    if prefix != KEY_PREFIX:
        problem(f"must start with {KEY_PREFIX}_")
    if scope not in KNOWN_SCOPES:
        problem(f"scope {scope!r} is not a known scope")
    elif scope not in DOGFOOD_SCOPES:
        problem(f"scope {scope!r} is broader than dogfood allows")
    if len(secret) != _SECRET_LENGTH:
        problem(f"secret must be {_SECRET_LENGTH} characters")


def _check_spend(spend: object, issues: list[DogfoodIssue]) -> None:
    def problem(field: str, message: str) -> None:
        issues.append(DogfoodIssue("spend", f"spend.{field}", message))

    if not isinstance(spend, Mapping):
        issues.append(DogfoodIssue("spend", "spend", "guardrails are missing or not a mapping"))
        return

    monthly = _amount(spend, "monthly_ceiling", problem)
    if monthly is not None and monthly <= 0:
        problem("monthly_ceiling", "must be positive")
        monthly = None

    per_job = _amount(spend, "per_job_ceiling", problem)
    if per_job is not None:
        if per_job <= 0:
            problem("per_job_ceiling", "must be positive")
        elif monthly is not None and per_job > monthly:
            problem("per_job_ceiling", "exceeds monthly_ceiling")

    alert = spend.get("alert_at_percent")
    if alert is None:
        problem("alert_at_percent", "is missing")
    elif isinstance(alert, bool) or not isinstance(alert, int):
        problem("alert_at_percent", "must be an integer")
    elif not 1 <= alert <= 99:
        problem("alert_at_percent", "must be between 1 and 99")

    if spend.get("hard_stop") is not True:
        problem("hard_stop", "must be enabled")

    if "spent_to_date" in spend:
        spent = _amount(spend, "spent_to_date", problem)
        if spent is not None:
            if spent < 0:
                problem("spent_to_date", "must not be negative")
            elif monthly is not None and spent >= monthly:
                problem("spent_to_date", "has reached monthly_ceiling")


def _amount(spend: Mapping[str, Any], key: str, problem: _Problem) -> Decimal | None:
    """Parse ``spend[key]`` as an exact amount with at most two decimals."""
    value = spend.get(key)
    if value is None:
        problem(key, "is missing")
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str, Decimal)):
        problem(key, "must be an integer, Decimal or decimal string")
        return None
    try:
        amount = Decimal(value.strip() if isinstance(value, str) else value)
    except InvalidOperation:
        problem(key, "is not a valid amount")
        return None
    if not amount.is_finite():
        problem(key, "is not a valid amount")
        return None
    if -amount.as_tuple().exponent > 2:  # type: ignore[operator]
        problem(key, "has more than two decimal places")
        return None
    return amount
