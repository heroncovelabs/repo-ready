"""Compare the optional flags of two argparse CLI versions for backward compatibility.

Pure standard library.  :func:`checkCliFlagCompat` takes an older and a newer
CLI, each as an :class:`argparse.ArgumentParser` or as a flag snapshot (a
mapping of ``dest`` to its option strings, as returned by
:func:`snapshotParserFlags`), and returns a :class:`CliFlagCompatReport`
holding one :class:`CliFlagFinding` per change plus a
:class:`CliFlagCompatSummary`.

Snapshots let a public repo or private repo keep the flags of a released
version as JSON and compare the current parser against them in CI.

An old option is matched to a new one by ``dest``; failing that, by a shared
option string, so renaming only the ``dest`` is not a change.  A change is
*breaking* when a command line that worked with the old CLI may fail with
the new one:

``option_removed`` (breaking)
    No new option has the old ``dest`` or any of its option strings.
``short_flag_changed`` / ``long_flag_changed`` (breaking)
    A matched option lost a short (``-v``) or long (``--verbose``, ``-verbose``)
    option string and gained one of the same form.  Lost and gained strings
    are paired in sorted order.
``short_flag_removed`` / ``long_flag_removed`` (breaking)
    A matched option lost an option string with no same-form replacement.
``flag_added`` (compatible)
    A matched option gained an option string that replaces nothing.
``option_added`` (compatible)
    A new option matched by no old option.

Only optional arguments are compared; positionals and subcommands are not.
Findings are sorted by ``dest``, then kind in :data:`CHANGE_KINDS` order, then
old and new option string, so the result depends only on the flags.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "CliFlagCompatReport",
    "CliFlagCompatSummary",
    "CliFlagFinding",
    "checkCliFlagCompat",
    "snapshotParserFlags",
]

#: Kinds of change, in the order they are reported for one ``dest``.
CHANGE_KINDS = (
    "option_removed",
    "short_flag_changed",
    "long_flag_changed",
    "short_flag_removed",
    "long_flag_removed",
    "flag_added",
    "option_added",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Kinds that break backward compatibility.
BREAKING_KINDS = frozenset(
    {
        "option_removed",
        "short_flag_changed",
        "long_flag_changed",
        "short_flag_removed",
        "long_flag_removed",
    }
)

FlagSnapshot = dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class CliFlagFinding:
    """One flag change between two CLI versions.

    ``dest`` is the old option's ``dest``, or the new one's for
    ``option_added``.  ``old`` and ``new`` are the option strings involved,
    ``None`` when absent; for ``option_removed`` and ``option_added`` they are
    the option's full tuple of option strings.
    """

    kind: str
    dest: str
    breaking: bool
    old: str | tuple[str, ...] | None
    new: str | tuple[str, ...] | None
    message: str

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        for key in ("old", "new"):
            if isinstance(data[key], tuple):
                data[key] = list(data[key])
        return data


@dataclass(frozen=True)
class CliFlagCompatSummary:
    """Counts of breaking and compatible findings."""

    breaking: int
    compatible: int

    @property
    def total(self) -> int:
        return self.breaking + self.compatible

    @property
    def is_backward_compatible(self) -> bool:
        return self.breaking == 0

    def to_dict(self) -> dict[str, object]:
        return {
            "breaking": self.breaking,
            "compatible": self.compatible,
            "total": self.total,
            "is_backward_compatible": self.is_backward_compatible,
        }


@dataclass(frozen=True)
class CliFlagCompatReport:
    """The findings of :func:`checkCliFlagCompat` and their summary."""

    findings: tuple[CliFlagFinding, ...]
    summary: CliFlagCompatSummary

    def to_dict(self) -> dict[str, object]:
        return {
            "findings": [finding.to_dict() for finding in self.findings],
            "summary": self.summary.to_dict(),
        }


def _is_short(flag: str) -> bool:
    return len(flag) == 2


def _validate_flag(flag: object, label: str, dest: str) -> str:
    if not isinstance(flag, str):
        raise TypeError(f"{label} option string for {dest!r} must be a str, got {type(flag).__name__}")
    if len(flag) < 2 or flag[0].isalnum() or flag[0].isspace() or flag.strip(flag[0]) == "":
        raise ValueError(f"{label} option string {flag!r} for {dest!r} is not a valid optional flag")
    return flag


def snapshotParserFlags(parser: argparse.ArgumentParser) -> FlagSnapshot:
    """Return ``{dest: sorted option strings}`` for every optional argument of ``parser``.

    Raises:
        TypeError: When ``parser`` is not an :class:`argparse.ArgumentParser`.
    """
    if not isinstance(parser, argparse.ArgumentParser):
        raise TypeError(f"parser must be an argparse.ArgumentParser, got {type(parser).__name__}")
    snapshot: dict[str, set[str]] = {}
    for action in parser._actions:
        if action.option_strings:
            snapshot.setdefault(action.dest, set()).update(action.option_strings)
    return {dest: tuple(sorted(flags)) for dest, flags in sorted(snapshot.items())}


def _load(cli: object, label: str) -> FlagSnapshot:
    if isinstance(cli, argparse.ArgumentParser):
        return snapshotParserFlags(cli)
    if not isinstance(cli, Mapping):
        raise TypeError(f"{label} must be an argparse.ArgumentParser or a mapping, got {type(cli).__name__}")
    snapshot: FlagSnapshot = {}
    owners: dict[str, str] = {}
    for dest, flags in cli.items():
        if not isinstance(dest, str) or not dest:
            raise ValueError(f"{label} dest must be a non-empty str, got {dest!r}")
        if isinstance(flags, (str, bytes)) or not isinstance(flags, (list, tuple, set, frozenset)):
            raise TypeError(f"{label} flags for {dest!r} must be a list of option strings")
        if not flags:
            raise ValueError(f"{label} option {dest!r} has no option strings")
        for flag in flags:
            _validate_flag(flag, label, dest)
            if owners.setdefault(flag, dest) != dest:
                raise ValueError(f"{label} option string {flag!r} is used by both {owners[flag]!r} and {dest!r}")
        snapshot[dest] = tuple(sorted(flags))
    return dict(sorted(snapshot.items()))


def _match(old: FlagSnapshot, new: FlagSnapshot) -> dict[str, str]:
    """Map each old ``dest`` to the new ``dest`` it survives as."""
    matches = {dest: dest for dest in old if dest in new}
    claimed = set(matches.values())
    owners = {flag: dest for dest, flags in new.items() for flag in flags}
    for dest, flags in old.items():
        if dest in matches:
            continue
        for flag in flags:
            candidate = owners.get(flag)
            if candidate is not None and candidate not in claimed:
                matches[dest] = candidate
                claimed.add(candidate)
                break
    return matches


def _finding(
    kind: str,
    dest: str,
    old: str | tuple[str, ...] | None,
    new: str | tuple[str, ...] | None,
    message: str,
) -> CliFlagFinding:
    return CliFlagFinding(kind, dest, kind in BREAKING_KINDS, old, new, message)


def _compare_flags(dest: str, old_flags: tuple[str, ...], new_flags: tuple[str, ...]) -> list[CliFlagFinding]:
    findings: list[CliFlagFinding] = []
    lost = sorted(set(old_flags) - set(new_flags))
    gained = sorted(set(new_flags) - set(old_flags))
    for form, is_short in (("short", True), ("long", False)):
        lost_form = [flag for flag in lost if _is_short(flag) == is_short]
        gained_form = [flag for flag in gained if _is_short(flag) == is_short]
        for before, after in zip(lost_form, gained_form):
            findings.append(
                _finding(f"{form}_flag_changed", dest, before, after, f"option {dest!r} {form} flag {before} was renamed to {after}")
            )
        for before in lost_form[len(gained_form):]:
            findings.append(_finding(f"{form}_flag_removed", dest, before, None, f"option {dest!r} {form} flag {before} was removed"))
        for after in gained_form[len(lost_form):]:
            findings.append(_finding("flag_added", dest, None, after, f"option {dest!r} gained flag {after}"))
    return findings


def _sort_key(finding: CliFlagFinding) -> tuple[str, int, str, str]:
    def text(value: str | tuple[str, ...] | None) -> str:
        if value is None:
            return ""
        return value if isinstance(value, str) else " ".join(value)

    return (finding.dest, _KIND_ORDER[finding.kind], text(finding.old), text(finding.new))


def checkCliFlagCompat(oldCli: object, newCli: object) -> CliFlagCompatReport:
    """Classify the optional-flag changes from ``oldCli`` to ``newCli``.

    Args:
        oldCli: The older CLI, as an :class:`argparse.ArgumentParser` or a
            mapping of ``dest`` to a list of option strings.
        newCli: The newer CLI, in the same forms.

    Returns:
        A report whose ``findings`` are sorted by dest, kind and option
        strings and whose ``summary`` counts breaking and compatible
        findings.  No findings means the flags are unchanged.

    Raises:
        TypeError: When a CLI is neither a parser nor a mapping, or a snapshot
            holds flags that are not a list of strings.
        ValueError: When a snapshot has an empty dest, an option with no
            option strings, a malformed option string, or one option string
            shared by two dests.
    """
    old = _load(oldCli, "oldCli")
    new = _load(newCli, "newCli")
    matches = _match(old, new)
    findings: list[CliFlagFinding] = []
    for dest, flags in old.items():
        if dest in matches:
            findings.extend(_compare_flags(dest, flags, new[matches[dest]]))
        else:
            findings.append(_finding("option_removed", dest, flags, None, f"option {dest!r} ({', '.join(flags)}) was removed"))
    matched_new = set(matches.values())
    for dest, flags in new.items():
        if dest not in matched_new:
            findings.append(_finding("option_added", dest, None, flags, f"option {dest!r} ({', '.join(flags)}) was added"))
    ordered = tuple(sorted(findings, key=_sort_key))
    breaking = sum(finding.breaking for finding in ordered)
    return CliFlagCompatReport(ordered, CliFlagCompatSummary(breaking, len(ordered) - breaking))
