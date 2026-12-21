"""Track secret age against rotation policies without touching secret values.

:func:`audit_secret_rotation` takes secret metadata records, each a mapping
with:

- ``name``: the non-empty secret identifier (for example ``DEPLOY_TOKEN``);
- ``policy``: the name of the :class:`RotationPolicy` that applies to it;
- ``last_rotated``: the date of the last rotation, as a :class:`datetime.date`
  (a :class:`datetime.datetime` is truncated to its date) or an ISO
  ``YYYY-MM-DD`` string.

Only these three keys are ever read. Any other key, including one holding
the secret value itself, is ignored and never copied into findings, reports,
rendered text or error messages; errors identify a bad record by its index
rather than echoing its contents.

Each secret is classified against its policy as of a fixed ``as_of`` date:

- ``overdue``: its age exceeds the policy's ``max_age_days``;
- ``due_soon``: it is within ``warn_within_days`` of the limit;
- ``current``: otherwise.

:data:`DEFAULT_POLICIES` rotates public repo secrets every 30 days and private
repo secrets every 90 days. No clock is read and findings are sorted by
status, days remaining and name, so results are fully deterministic. Only the
Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import date, datetime

__all__ = [
    "DEFAULT_POLICIES",
    "STATUSES",
    "RotationPolicy",
    "RotationReport",
    "SecretAgeFinding",
    "audit_secret_rotation",
    "render_rotation_markdown",
]

OVERDUE = "overdue"
DUE_SOON = "due_soon"
CURRENT = "current"

# Statuses from most to least urgent; findings are reported in this order.
STATUSES = (OVERDUE, DUE_SOON, CURRENT)

_STATUS_ORDER = {status: index for index, status in enumerate(STATUSES)}

SIGNATURE = "The Ormas team"


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class RotationPolicy:
    """A secret must be rotated at most ``max_age_days`` after its last rotation.

    Secrets within ``warn_within_days`` of that limit are reported as due soon.
    """

    name: str
    max_age_days: int
    warn_within_days: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("policy name must be a non-empty string")
        if not _is_int(self.max_age_days) or self.max_age_days <= 0:
            raise ValueError(f"policy {self.name!r}: max_age_days must be a positive integer")
        if not _is_int(self.warn_within_days) or not 0 <= self.warn_within_days < self.max_age_days:
            raise ValueError(
                f"policy {self.name!r}: warn_within_days must be an integer from 0 to max_age_days - 1"
            )


DEFAULT_POLICIES: Mapping[str, RotationPolicy] = {
    "public repo": RotationPolicy("public repo", max_age_days=30, warn_within_days=7),
    "private repo": RotationPolicy("private repo", max_age_days=90, warn_within_days=14),
}


@dataclass(frozen=True)
class SecretAgeFinding:
    """Rotation status of one secret; ``days_remaining`` is negative when overdue."""

    name: str
    policy: str
    last_rotated: date
    age_days: int
    max_age_days: int
    days_remaining: int
    status: str
    message: str

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["last_rotated"] = self.last_rotated.isoformat()
        return data


@dataclass(frozen=True)
class RotationReport:
    """All findings of one audit, most urgent first."""

    as_of: date
    findings: tuple[SecretAgeFinding, ...]

    @property
    def counts(self) -> dict[str, int]:
        return {status: sum(f.status == status for f in self.findings) for status in STATUSES}

    @property
    def ok(self) -> bool:
        """True when no secret is overdue."""
        return self.counts[OVERDUE] == 0

    def to_dict(self) -> dict[str, object]:
        return {
            "as_of": self.as_of.isoformat(),
            "findings": [finding.to_dict() for finding in self.findings],
            "summary": {"secrets": len(self.findings), **self.counts, "ok": self.ok},
        }


def _as_date(value: object, label: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip())
        except ValueError:
            pass
    raise ValueError(f"{label} must be a date or an ISO YYYY-MM-DD string")


def _check_secret(
    index: int, record: object, as_of: date, policies: Mapping[str, RotationPolicy]
) -> SecretAgeFinding:
    label = f"secret record {index}"
    if not isinstance(record, Mapping):
        raise TypeError(f"{label} must be a mapping")
    name = record.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label}: name must be a non-empty string")
    name = name.strip()
    policy_name = record.get("policy")
    if not isinstance(policy_name, str) or policy_name not in policies:
        raise ValueError(f"{label} ({name}): policy must be one of {sorted(policies)}")
    policy = policies[policy_name]
    last_rotated = _as_date(record.get("last_rotated"), f"{label} ({name}): last_rotated")
    age_days = (as_of - last_rotated).days
    if age_days < 0:
        raise ValueError(f"{label} ({name}): last_rotated is after the as_of date")
    days_remaining = policy.max_age_days - age_days
    if days_remaining < 0:
        status, detail = OVERDUE, f"is {-days_remaining} day(s) past its rotation deadline"
    elif days_remaining <= policy.warn_within_days:
        status, detail = DUE_SOON, f"must be rotated within {days_remaining} day(s)"
    else:
        status, detail = CURRENT, f"has {days_remaining} day(s) until rotation"
    message = f"{name} ({policy_name} policy, {policy.max_age_days}-day limit) is {age_days} day(s) old and {detail}"
    return SecretAgeFinding(
        name, policy_name, last_rotated, age_days, policy.max_age_days, days_remaining, status, message
    )


def audit_secret_rotation(
    secrets: Iterable[Mapping[str, object]],
    *,
    as_of: date,
    policies: Mapping[str, RotationPolicy] | None = None,
) -> RotationReport:
    """Classify every secret record against its rotation policy as of ``as_of``.

    ``policies`` maps policy names to :class:`RotationPolicy` objects and
    defaults to :data:`DEFAULT_POLICIES`.

    Raises:
        TypeError: When ``secrets`` is not an iterable of mappings, ``as_of``
            is not a date or ``policies`` is not a mapping of policies.
        ValueError: When a record is missing a field, names an unknown
            policy, has an invalid or future ``last_rotated`` date, or
            repeats a secret name.
    """
    if isinstance(as_of, datetime):
        as_of = as_of.date()
    elif not isinstance(as_of, date):
        raise TypeError("as_of must be a date")
    if policies is None:
        policies = DEFAULT_POLICIES
    if not isinstance(policies, Mapping) or not all(
        isinstance(policy, RotationPolicy) for policy in policies.values()
    ):
        raise TypeError("policies must map names to RotationPolicy objects")
    if isinstance(secrets, (str, bytes, Mapping)) or not isinstance(secrets, Iterable):
        raise TypeError("secrets must be an iterable of mappings")
    findings: list[SecretAgeFinding] = []
    seen: set[str] = set()
    for index, record in enumerate(secrets):
        finding = _check_secret(index, record, as_of, policies)
        if finding.name in seen:
            raise ValueError(f"secret record {index}: duplicate secret name {finding.name!r}")
        seen.add(finding.name)
        findings.append(finding)
    findings.sort(key=lambda f: (_STATUS_ORDER[f.status], f.days_remaining, f.name))
    return RotationReport(as_of, tuple(findings))


def render_rotation_markdown(report: RotationReport) -> str:
    """Render ``report`` as a Markdown table signed by the Ormas team."""
    counts = report.counts
    lines = [
        f"## Secret rotation audit ({report.as_of.isoformat()})",
        "",
        f"{len(report.findings)} secret(s): {counts[OVERDUE]} overdue, "
        f"{counts[DUE_SOON]} due soon, {counts[CURRENT]} current.",
        "",
    ]
    if report.findings:
        lines += [
            "| Secret | Policy | Last rotated | Age (days) | Days remaining | Status |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        lines += [
            f"| `{f.name}` | {f.policy} | {f.last_rotated.isoformat()} | {f.age_days} "
            f"| {f.days_remaining} | {f.status} |"
            for f in report.findings
        ]
        lines.append("")
    lines.append(f"_{SIGNATURE}_")
    return "\n".join(lines) + "\n"
