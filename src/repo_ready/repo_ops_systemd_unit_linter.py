"""Lint systemd service and timer unit files for hardening and restart gaps.

``lint_systemd_unit(name, text)`` parses the text of one unit file -- nothing
is read from disk -- and returns :class:`SystemdUnitFinding` records.  The
unit type comes from the file name suffix, which must be ``.service`` or
``.timer``.  ``lint_systemd_units(units)`` lints a mapping of file name to
text, in sorted name order, so one call covers every unit shipped by a public
repo or private repo.

Service units (``.service``)
----------------------------
- ``missing-section`` (error): there is no ``[Service]`` section;
- ``missing-restart`` (warning): ``Restart=`` is unset or ``no`` for a
  long-running service (``Type=oneshot`` services are exempt);
- ``missing-restart-sec`` (info): a restart policy is set without
  ``RestartSec=``, so a crashing service restarts in a tight loop;
- ``runs-as-root`` (warning): neither ``User=`` (other than ``root``) nor
  ``DynamicUser=yes`` is set;
- ``missing-hardening`` (warning): a directive of :data:`HARDENING_DIRECTIVES`
  is unset;
- ``weak-hardening`` (warning): such a directive is set to a value that does
  not harden anything (for example ``PrivateTmp=no``).

Timer units (``.timer``)
------------------------
- ``missing-section`` (error): there is no ``[Timer]`` section;
- ``missing-trigger`` (error): no ``On*=`` trigger directive is set;
- ``missing-persistent`` (info): ``OnCalendar=`` is set but
  ``Persistent=`` is not true, so runs missed while powered off are skipped;
- ``missing-wanted-by`` (warning): ``[Install]`` has no ``WantedBy=``, so
  the timer is never started by ``systemctl enable``.

Parsing follows systemd: ``#`` and ``;`` start comment lines, a trailing
backslash continues a line, and the last assignment of a directive wins (an
empty assignment resets it).  Findings come in the order of the lists above,
so the result depends only on the input.

Errors
------
``TypeError`` for wrongly typed inputs and ``ValueError`` for an unsupported
file name suffix or malformed unit syntax.  Error messages name the line at
fault, never its content.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "HARDENING_DIRECTIVES",
    "SystemdUnitFinding",
    "lint_systemd_unit",
    "lint_systemd_units",
]

#: Hardening directives every service should set, with the values that are
#: accepted as hardened.  ``None`` means "any true boolean".
HARDENING_DIRECTIVES: dict[str, frozenset[str] | None] = {
    "NoNewPrivileges": None,
    "PrivateTmp": None,
    "ProtectSystem": frozenset({"strict", "full", "yes", "true", "on", "1"}),
    "ProtectHome": frozenset({"yes", "true", "on", "1", "read-only", "tmpfs"}),
    "ProtectKernelTunables": None,
    "ProtectKernelModules": None,
    "ProtectControlGroups": None,
    "RestrictSUIDSGID": None,
}

_TRUE_VALUES = frozenset({"1", "yes", "y", "true", "t", "on"})
_TIMER_TRIGGERS = (
    "OnActiveSec",
    "OnBootSec",
    "OnStartupSec",
    "OnUnitActiveSec",
    "OnUnitInactiveSec",
    "OnCalendar",
)
_SUFFIXES = (".service", ".timer")


@dataclass(frozen=True)
class SystemdUnitFinding:
    """One lint problem found in a unit file.

    ``line`` is the 1-based line of the offending assignment, or ``None``
    when the problem is a missing directive or section.
    """

    code: str
    severity: str
    unit: str
    directive: str
    message: str
    line: int | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the finding."""
        return {
            "code": self.code,
            "severity": self.severity,
            "unit": self.unit,
            "directive": self.directive,
            "message": self.message,
            "line": self.line,
        }


@dataclass(frozen=True)
class _Setting:
    """The effective value of a directive and the line that set it."""

    value: str
    line: int


_Sections = dict[str, dict[str, _Setting]]


def lint_systemd_unit(name: str, text: str) -> list[SystemdUnitFinding]:
    """Return the lint findings for the unit file ``name`` with content ``text``.

    Raises ``TypeError`` for non-string arguments and ``ValueError`` for an
    unsupported suffix or malformed unit syntax.
    """
    if not isinstance(name, str):
        raise TypeError(f"unit name must be a string, got {type(name).__name__}")
    if not isinstance(text, str):
        raise TypeError(f"unit text must be a string, got {type(text).__name__}")
    stem, _, suffix = name.rpartition(".")
    if not stem.strip() or f".{suffix}" not in _SUFFIXES:
        raise ValueError("unit name must end in .service or .timer")
    sections = _parse(text)
    if suffix == "service":
        return _lint_service(name, sections)
    return _lint_timer(name, sections)


def lint_systemd_units(units: Mapping[str, str]) -> list[SystemdUnitFinding]:
    """Lint every ``name -> text`` entry of ``units`` in sorted name order."""
    if not isinstance(units, Mapping):
        raise TypeError("units must be a mapping of file name to text")
    names = list(units)
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"unit name must be a string, got {type(name).__name__}")
    findings: list[SystemdUnitFinding] = []
    for name in sorted(names):
        findings.extend(lint_systemd_unit(name, units[name]))
    return findings


def _lint_service(unit: str, sections: _Sections) -> list[SystemdUnitFinding]:
    if "Service" not in sections:
        message = "unit has no [Service] section"
        return [_missing(unit, "missing-section", "error", "[Service]", message)]
    service = sections["Service"]
    findings: list[SystemdUnitFinding] = []

    restart = service.get("Restart")
    restarts = restart is not None and restart.value not in ("", "no")
    if not restarts and _value(service, "Type") != "oneshot":
        findings.append(
            _finding(
                unit,
                "missing-restart",
                "warning",
                "Restart",
                "long-running service has no restart policy",
                restart,
            )
        )
    if restarts and not _value(service, "RestartSec"):
        findings.append(
            _missing(
                unit,
                "missing-restart-sec",
                "info",
                "RestartSec",
                "restart policy is set without RestartSec",
            )
        )

    user = _value(service, "User")
    dynamic_user = _value(service, "DynamicUser").lower() in _TRUE_VALUES
    if not dynamic_user and user in ("", "root", "0"):
        findings.append(
            _finding(
                unit,
                "runs-as-root",
                "warning",
                "User",
                "service runs as root; set User= or DynamicUser=yes",
                service.get("User"),
            )
        )

    for directive, accepted in HARDENING_DIRECTIVES.items():
        setting = service.get(directive)
        if setting is None or not setting.value:
            message = f"{directive}= is not set"
            findings.append(_missing(unit, "missing-hardening", "warning", directive, message))
        elif setting.value.lower() not in (accepted or _TRUE_VALUES):
            findings.append(
                _finding(
                    unit,
                    "weak-hardening",
                    "warning",
                    directive,
                    f"{directive}= does not enable hardening",
                    setting,
                )
            )
    return findings


def _lint_timer(unit: str, sections: _Sections) -> list[SystemdUnitFinding]:
    if "Timer" not in sections:
        message = "unit has no [Timer] section"
        return [_missing(unit, "missing-section", "error", "[Timer]", message)]
    timer = sections["Timer"]
    findings: list[SystemdUnitFinding] = []

    if not any(_value(timer, trigger) for trigger in _TIMER_TRIGGERS):
        findings.append(
            _missing(unit, "missing-trigger", "error", "OnCalendar", "timer has no On*= trigger")
        )
    if _value(timer, "OnCalendar") and _value(timer, "Persistent").lower() not in _TRUE_VALUES:
        findings.append(
            _finding(
                unit,
                "missing-persistent",
                "info",
                "Persistent",
                "calendar timer skips runs missed while the machine was off",
                timer.get("Persistent"),
            )
        )
    if not _value(sections.get("Install", {}), "WantedBy"):
        findings.append(
            _missing(
                unit,
                "missing-wanted-by",
                "warning",
                "WantedBy",
                "timer has no [Install] WantedBy= and is never enabled",
            )
        )
    return findings


def _parse(text: str) -> _Sections:
    """Return section -> directive -> effective setting for ``text``."""
    sections: _Sections = {}
    current: dict[str, _Setting] | None = None
    for number, line in _logical_lines(text):
        if line.startswith("["):
            if not line.endswith("]") or not line[1:-1].strip():
                raise ValueError(f"line {number}: malformed section header")
            current = sections.setdefault(line[1:-1].strip(), {})
            continue
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key:
            raise ValueError(f"line {number}: expected Key=Value assignment")
        if current is None:
            raise ValueError(f"line {number}: assignment outside of a section")
        current[key] = _Setting(value.strip(), number)
    return sections


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Return the non-comment lines of ``text`` with continuations joined."""
    lines: list[tuple[int, str]] = []
    pending: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not pending:
            if not stripped or stripped[0] in "#;":
                continue
            start = number
        elif stripped[:1] in ("#", ";"):
            continue
        if stripped.endswith("\\"):
            pending.append(stripped[:-1])
            continue
        pending.append(stripped)
        lines.append((start, " ".join(pending).strip()))
        pending = []
    if pending:
        lines.append((start, " ".join(pending).strip()))
    return lines


def _value(settings: Mapping[str, _Setting], directive: str) -> str:
    setting = settings.get(directive)
    return setting.value if setting is not None else ""


def _missing(
    unit: str, code: str, severity: str, directive: str, message: str
) -> SystemdUnitFinding:
    return SystemdUnitFinding(code, severity, unit, directive, message)


def _finding(
    unit: str,
    code: str,
    severity: str,
    directive: str,
    message: str,
    setting: _Setting | None,
) -> SystemdUnitFinding:
    line = setting.line if setting is not None else None
    return SystemdUnitFinding(code, severity, unit, directive, message, line)
