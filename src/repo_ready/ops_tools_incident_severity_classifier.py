"""Classify operational incidents into SEV1-SEV4.

Three dimensions are graded independently and the most severe grade wins:

=================  ========  =============  ==============  ============
Dimension          SEV1      SEV2           SEV3            SEV4
=================  ========  =============  ==============  ============
customer impact    full      partial        degraded        none
                   outage    outage
data integrity     lost,     at_risk        -               intact
                   corrupted
consensus risk     diverged  quorum_at_     reduced_        none
                             risk           redundancy
=================  ========  =============  ==============  ============

Customer impact is then adjusted:

* a partial outage or degradation affecting at least
  :data:`BROAD_IMPACT_PERCENT` percent of customers moves up one level;
* a workaround moves it down one level, except during a full outage.

Neither adjustment applies when the customer impact is ``none``, and neither
ever changes the data integrity or consensus risk grades.

The repo kind (``public repo`` or ``private repo``) is recorded in the result
and never changes the severity. The classifier is a pure function of its
input: it reads no clock, environment, network or files.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum, IntEnum

BROAD_IMPACT_PERCENT = 50
SIGNATURE = "The Ormas team"

_INCIDENT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class Severity(IntEnum):
    """Incident severity; a lower value is more severe."""

    SEV1 = 1
    SEV2 = 2
    SEV3 = 3
    SEV4 = 4


class CustomerImpact(str, Enum):
    NONE = "none"
    DEGRADED = "degraded"
    PARTIAL_OUTAGE = "partial_outage"
    FULL_OUTAGE = "full_outage"


class DataIntegrity(str, Enum):
    INTACT = "intact"
    AT_RISK = "at_risk"
    CORRUPTED = "corrupted"
    LOST = "lost"


class ConsensusRisk(str, Enum):
    NONE = "none"
    REDUCED_REDUNDANCY = "reduced_redundancy"
    QUORUM_AT_RISK = "quorum_at_risk"
    DIVERGED = "diverged"


class RepoKind(str, Enum):
    PUBLIC = "public repo"
    PRIVATE = "private repo"


_CUSTOMER_GRADES = {
    CustomerImpact.NONE: Severity.SEV4,
    CustomerImpact.DEGRADED: Severity.SEV3,
    CustomerImpact.PARTIAL_OUTAGE: Severity.SEV2,
    CustomerImpact.FULL_OUTAGE: Severity.SEV1,
}
_DATA_GRADES = {
    DataIntegrity.INTACT: Severity.SEV4,
    DataIntegrity.AT_RISK: Severity.SEV2,
    DataIntegrity.CORRUPTED: Severity.SEV1,
    DataIntegrity.LOST: Severity.SEV1,
}
_CONSENSUS_GRADES = {
    ConsensusRisk.NONE: Severity.SEV4,
    ConsensusRisk.REDUCED_REDUNDANCY: Severity.SEV3,
    ConsensusRisk.QUORUM_AT_RISK: Severity.SEV2,
    ConsensusRisk.DIVERGED: Severity.SEV1,
}

_REQUIRED_FIELDS = ("incident_id", "customer_impact", "data_integrity", "consensus_risk", "repo_kind")
_OPTIONAL_FIELDS = ("affected_percent", "workaround_available")


@dataclass(frozen=True)
class Incident:
    """Validated facts about one incident.

    Enum fields also accept their string values. Invalid values raise
    :class:`ValueError`, so an unknown input is never graded as harmless.
    """

    incident_id: str
    customer_impact: CustomerImpact
    data_integrity: DataIntegrity
    consensus_risk: ConsensusRisk
    repo_kind: RepoKind
    affected_percent: int = 0
    workaround_available: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.incident_id, str) or not _INCIDENT_ID.fullmatch(self.incident_id):
            raise ValueError(f"invalid incident_id: {self.incident_id!r}")
        for name, enum_type in (
            ("customer_impact", CustomerImpact),
            ("data_integrity", DataIntegrity),
            ("consensus_risk", ConsensusRisk),
            ("repo_kind", RepoKind),
        ):
            value = getattr(self, name)
            try:
                member = enum_type(value)
            except ValueError:
                allowed = ", ".join(item.value for item in enum_type)
                raise ValueError(f"invalid {name}: {value!r} (expected one of: {allowed})") from None
            object.__setattr__(self, name, member)
        percent = self.affected_percent
        if type(percent) is not int or not 0 <= percent <= 100:
            raise ValueError(f"affected_percent must be an integer from 0 to 100: {percent!r}")
        if type(self.workaround_available) is not bool:
            raise ValueError(f"workaround_available must be a boolean: {self.workaround_available!r}")

    @classmethod
    def from_dict(cls, record: Mapping[str, object]) -> Incident:
        """Build an incident, rejecting missing and unknown fields."""
        if not isinstance(record, Mapping):
            raise ValueError("incident record must be an object")
        missing = [name for name in _REQUIRED_FIELDS if name not in record]
        if missing:
            raise ValueError(f"missing field(s): {', '.join(missing)}")
        unknown = sorted(str(k) for k in record if k not in _REQUIRED_FIELDS + _OPTIONAL_FIELDS)
        if unknown:
            raise ValueError(f"unknown field(s): {', '.join(unknown)}")
        return cls(**record)


@dataclass(frozen=True)
class Classification:
    """The Graded outcome for one incident.

    ``drivers`` names the dimensions that set the severity; it is empty for
    SEV4, where no dimension raised it.
    """

    incident_id: str
    repo_kind: RepoKind
    severity: Severity
    customer_grade: Severity
    data_grade: Severity
    consensus_grade: Severity
    drivers: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "incident_id": self.incident_id,
            "repo_kind": self.repo_kind.value,
            "severity": self.severity.name,
            "grades": {
                "customer_impact": self.customer_grade.name,
                "data_integrity": self.data_grade.name,
                "consensus_risk": self.consensus_grade.name,
            },
            "drivers": list(self.drivers),
        }


def _customer_grade(incident: Incident) -> Severity:
    impact = incident.customer_impact
    grade = int(_CUSTOMER_GRADES[impact])
    if impact in (CustomerImpact.NONE, CustomerImpact.FULL_OUTAGE):
        return Severity(grade)
    if incident.affected_percent >= BROAD_IMPACT_PERCENT:
        grade -= 1
    if incident.workaround_available:
        grade += 1
    return Severity(grade)


def classify(incident: Incident) -> Classification:
    """Grade each dimension and take the most severe."""
    grades = {
        "customer_impact": _customer_grade(incident),
        "data_integrity": _DATA_GRADES[incident.data_integrity],
        "consensus_risk": _CONSENSUS_GRADES[incident.consensus_risk],
    }
    severity = min(grades.values())
    drivers = tuple(
        name for name, grade in grades.items() if grade == severity and severity < Severity.SEV4
    )
    return Classification(
        incident_id=incident.incident_id,
        repo_kind=incident.repo_kind,
        severity=severity,
        customer_grade=grades["customer_impact"],
        data_grade=grades["data_integrity"],
        consensus_grade=grades["consensus_risk"],
        drivers=drivers,
    )


def classify_all(incidents: Iterable[Incident]) -> tuple[Classification, ...]:
    """Classify incidents, most severe first, then by incident id.

    Duplicate incident ids raise :class:`ValueError`.
    """
    results: dict[str, Classification] = {}
    for incident in incidents:
        if incident.incident_id in results:
            raise ValueError(f"duplicate incident_id: {incident.incident_id}")
        results[incident.incident_id] = classify(incident)
    return tuple(sorted(results.values(), key=lambda c: (c.severity, c.incident_id)))


def render_json(results: Iterable[Classification]) -> str:
    """Render classifications as one signed JSON document."""
    document = {
        "incidents": [result.to_dict() for result in results],
        "signed_by": SIGNATURE,
    }
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def render_markdown(results: Iterable[Classification]) -> str:
    """Render classifications as a signed Markdown table."""
    lines = [
        "# Graded incident severity",
        "",
        "| Incident | Repo | Severity | Drivers |",
        "| --- | --- | --- | --- |",
    ]
    for result in results:
        drivers = ", ".join(result.drivers) or "none"
        lines.append(
            f"| {result.incident_id} | {result.repo_kind.value} "
            f"| {result.severity.name} | {drivers} |"
        )
    lines += ["", SIGNATURE]
    return "\n".join(lines) + "\n"
