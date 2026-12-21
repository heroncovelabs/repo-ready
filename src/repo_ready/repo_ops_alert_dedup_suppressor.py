"""Deduplicate repeated operational alerts by content fingerprint and cooldown.

Pure standard library.  Each :class:`OpsAlert` is reduced to a content
fingerprint: a SHA-256 digest over its visibility (``"public repo"`` or
``"private repo"``), repository, source, severity, title, body and labels.
Text fields are case-folded and whitespace-collapsed, and labels are sorted,
so cosmetic differences do not defeat deduplication.

:func:`suppress_duplicate_alerts` walks the alerts in timestamp order (ties
keep their input order) and emits the first alert of each fingerprint.  Any
later alert with the same fingerprint that arrives less than ``cooldown_s``
seconds after the last *emitted* one is suppressed; once the cooldown has
elapsed the next occurrence is emitted again and reports how many duplicates
were suppressed since the previous emission.  A cooldown of ``0`` disables
suppression.  The result is fully deterministic for a given input.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "SEVERITIES",
    "VISIBILITIES",
    "AlertDecision",
    "OpsAlert",
    "SuppressionReport",
    "alert_fingerprint",
    "parse_alert",
    "render_suppression_markdown",
    "suppress_duplicate_alerts",
]

#: Severities from most to least severe.
SEVERITIES = ("critical", "high", "medium", "low", "info")

#: Repository visibilities an alert may be scoped to.
VISIBILITIES = ("public repo", "private repo")

SIGNATURE = "The Ormas team"


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


@dataclass(frozen=True)
class OpsAlert:
    """One operational alert; ``timestamp`` is whole seconds since an epoch."""

    source: str
    title: str
    timestamp: int
    severity: str = "medium"
    visibility: str = "private repo"
    repo: str = ""
    body: str = ""
    labels: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for name in ("source", "title", "severity", "visibility", "repo", "body"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} must be a string, got {getattr(self, name)!r}")
        if not self.source.strip():
            raise ValueError("source must be a non-empty string")
        if not self.title.strip():
            raise ValueError("title must be a non-empty string")
        if isinstance(self.timestamp, bool) or not isinstance(self.timestamp, int):
            raise ValueError(f"timestamp must be an integer, got {self.timestamp!r}")
        if self.timestamp < 0:
            raise ValueError(f"timestamp must be non-negative, got {self.timestamp}")
        if self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}, got {self.severity!r}")
        if self.visibility not in VISIBILITIES:
            raise ValueError(
                f"visibility must be one of {VISIBILITIES}, got {self.visibility!r}"
            )
        if not isinstance(self.labels, tuple) or not all(
            isinstance(label, str) for label in self.labels
        ):
            raise ValueError(f"labels must be a tuple of strings, got {self.labels!r}")


@dataclass(frozen=True)
class AlertDecision:
    """Whether one alert was emitted or suppressed, and why."""

    alert: OpsAlert
    fingerprint: str
    emitted: bool
    #: Duplicates suppressed since the previous emission (emitted alerts only).
    suppressed_since_last: int = 0
    #: Seconds until the cooldown ends (suppressed alerts only).
    cooldown_remaining_s: int = 0


@dataclass(frozen=True)
class SuppressionReport:
    """Ordered decisions for every input alert."""

    cooldown_s: int
    decisions: tuple[AlertDecision, ...]

    @property
    def emitted(self) -> tuple[OpsAlert, ...]:
        return tuple(d.alert for d in self.decisions if d.emitted)

    @property
    def suppressed(self) -> tuple[OpsAlert, ...]:
        return tuple(d.alert for d in self.decisions if not d.emitted)

    @property
    def unique_fingerprints(self) -> int:
        return len({d.fingerprint for d in self.decisions})


def alert_fingerprint(alert: OpsAlert) -> str:
    """Return the hex SHA-256 content fingerprint of ``alert``.

    The timestamp is excluded so repeats of the same alert share a fingerprint.
    """
    parts = [
        alert.visibility,
        _normalize(alert.repo),
        _normalize(alert.source),
        alert.severity,
        _normalize(alert.title),
        _normalize(alert.body),
        ",".join(sorted({_normalize(label) for label in alert.labels})),
    ]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def parse_alert(data: Mapping[str, object]) -> OpsAlert:
    """Build an :class:`OpsAlert` from a mapping, validating every field."""
    if not isinstance(data, Mapping):
        raise ValueError(f"alert must be a mapping, got {type(data).__name__}")
    for required in ("source", "title", "timestamp"):
        if required not in data:
            raise ValueError(f"alert is missing required field {required!r}")
    labels = data.get("labels", ())
    if isinstance(labels, str) or not isinstance(labels, Iterable):
        raise ValueError(f"labels must be a list of strings, got {labels!r}")
    return OpsAlert(
        source=data["source"],  # type: ignore[arg-type]
        title=data["title"],  # type: ignore[arg-type]
        timestamp=data["timestamp"],  # type: ignore[arg-type]
        severity=data.get("severity", "medium"),  # type: ignore[arg-type]
        visibility=data.get("visibility", "private repo"),  # type: ignore[arg-type]
        repo=data.get("repo", ""),  # type: ignore[arg-type]
        body=data.get("body", ""),  # type: ignore[arg-type]
        labels=tuple(labels),
    )


def suppress_duplicate_alerts(
    alerts: Iterable[OpsAlert | Mapping[str, object]], cooldown_s: int
) -> SuppressionReport:
    """Emit the first alert per fingerprint and suppress repeats within the cooldown."""
    if isinstance(cooldown_s, bool) or not isinstance(cooldown_s, int):
        raise ValueError(f"cooldown_s must be an integer, got {cooldown_s!r}")
    if cooldown_s < 0:
        raise ValueError(f"cooldown_s must be non-negative, got {cooldown_s}")

    parsed = [a if isinstance(a, OpsAlert) else parse_alert(a) for a in alerts]
    ordered = sorted(parsed, key=lambda a: a.timestamp)  # stable: ties keep input order

    last_emitted: dict[str, int] = {}
    suppressed_count: dict[str, int] = {}
    decisions: list[AlertDecision] = []
    for alert in ordered:
        fingerprint = alert_fingerprint(alert)
        previous = last_emitted.get(fingerprint)
        if previous is not None and alert.timestamp - previous < cooldown_s:
            suppressed_count[fingerprint] = suppressed_count.get(fingerprint, 0) + 1
            decisions.append(
                AlertDecision(
                    alert=alert,
                    fingerprint=fingerprint,
                    emitted=False,
                    cooldown_remaining_s=previous + cooldown_s - alert.timestamp,
                )
            )
            continue
        last_emitted[fingerprint] = alert.timestamp
        decisions.append(
            AlertDecision(
                alert=alert,
                fingerprint=fingerprint,
                emitted=True,
                suppressed_since_last=suppressed_count.pop(fingerprint, 0),
            )
        )
    return SuppressionReport(cooldown_s=cooldown_s, decisions=tuple(decisions))


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def render_suppression_markdown(report: SuppressionReport) -> str:
    """Render ``report`` as a deterministic Markdown summary."""
    lines = [
        "# Operational alert deduplication",
        "",
        f"- Cooldown: {report.cooldown_s}s",
        f"- Alerts received: {len(report.decisions)}",
        f"- Emitted: {len(report.emitted)}",
        f"- Suppressed: {len(report.suppressed)}",
        f"- Unique fingerprints: {report.unique_fingerprints}",
        "",
    ]
    if report.decisions:
        lines += [
            "| Time | Action | Visibility | Repo | Severity | Title | Fingerprint | Note |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for d in report.decisions:
            a = d.alert
            if d.emitted:
                action = "emit"
                note = f"{d.suppressed_since_last} suppressed since last"
            else:
                action = "suppress"
                note = f"cooldown {d.cooldown_remaining_s}s left"
            lines.append(
                f"| {a.timestamp} | {action} | {a.visibility} | {_cell(a.repo) or '-'} "
                f"| {a.severity} | {_cell(a.title)} | `{d.fingerprint[:12]}` | {note} |"
            )
    else:
        lines.append("No alerts received.")
    lines += ["", f"_{SIGNATURE}_", ""]
    return "\n".join(lines)
