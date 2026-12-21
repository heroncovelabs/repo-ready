"""Deterministic detection of breaking CLI changes from ``--help`` output.

``diff_argparse_flags`` compares two help texts in the format produced by
:mod:`argparse` and reports option flags (``-f`` / ``--flag``) and subcommands
that were removed, added, or renamed.  Only flag and subcommand *names* are
reported; help strings, metavars, and defaults (which may hold sensitive
values) never appear in the result.

Parsing rules:

* The ``usage:`` block (up to the first blank line) is skipped, since it only
  repeats the first spelling of each option and wraps unpredictably.
* An option entry is an indented line starting with ``-``.  Its aliases are
  the comma-separated spellings before the help column, for example
  ``-o OUT, --output OUT  write output`` declares ``-o`` and ``--output``.
* A subcommand entry is an indented ``{a,b,c}`` choices token, as argparse
  prints for subparsers (aliases included).
* Deeply indented lines are help-text continuations and are ignored.

A removed spelling is reported as a rename when its option entry still
exists under another spelling (``-o, --out`` -> ``-o, --output``), or when the
whole entry disappeared and exactly one brand-new entry carries the identical
help text.  Pairing only happens when it is unambiguous: one old and one new
spelling of the same kind (short or long).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["FlagDiff", "diff_argparse_flags"]

# argparse indents entries by two spaces per section level, while help-text
# continuation lines start at the help column (at least ~14 characters).
_MAX_ENTRY_INDENT = 8
_COLUMN_GAP_RE = re.compile(r"\s{2,}")
_FLAG_RE = re.compile(r"^--?[A-Za-z0-9][A-Za-z0-9_.-]*$")
_CHOICES_RE = re.compile(r"^\{([^{}\s]+)\}$")
_SUBCOMMAND_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")


@dataclass(frozen=True)
class FlagDiff:
    """Sorted differences between two CLI help texts.

    ``renamed_flags`` holds ``(old, new)`` pairs; spellings that appear there
    are not repeated in ``removed_flags`` or ``added_flags``.
    """

    removed_flags: tuple[str, ...] = ()
    added_flags: tuple[str, ...] = ()
    renamed_flags: tuple[tuple[str, str], ...] = ()
    removed_subcommands: tuple[str, ...] = ()
    added_subcommands: tuple[str, ...] = ()

    @property
    def breaking(self) -> bool:
        """True when an existing invocation may stop working."""
        return bool(self.removed_flags or self.renamed_flags or self.removed_subcommands)


@dataclass(frozen=True)
class _Option:
    """One option entry: its alias spellings and normalized help text."""

    flags: frozenset[str]
    help: str


def diff_argparse_flags(before_help: str, after_help: str) -> FlagDiff:
    """Compare two ``--help`` outputs and return their flag differences.

    Malformed or empty help text simply yields fewer parsed entries; only
    non-string arguments raise :class:`TypeError`.
    """
    for name, value in (("before_help", before_help), ("after_help", after_help)):
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string")

    before_options, before_commands = _parse_help(before_help)
    after_options, after_commands = _parse_help(after_help)
    before_flags = _all_flags(before_options)
    after_flags = _all_flags(after_options)
    removed = before_flags - after_flags
    added = after_flags - before_flags

    renames: dict[str, str] = {}
    for option in before_options:
        gone = option.flags & removed
        if not gone:
            continue
        candidates = _rename_candidates(option, before_options, after_options, before_flags)
        unclaimed = (candidates & added) - set(renames.values())
        renames.update(_pair_by_kind(gone, unclaimed))

    return FlagDiff(
        removed_flags=tuple(sorted(removed - renames.keys())),
        added_flags=tuple(sorted(added - set(renames.values()))),
        renamed_flags=tuple(sorted(renames.items())),
        removed_subcommands=tuple(sorted(before_commands - after_commands)),
        added_subcommands=tuple(sorted(after_commands - before_commands)),
    )


def _parse_help(help_text: str) -> tuple[tuple[_Option, ...], frozenset[str]]:
    """Return the option entries and subcommand names found in ``help_text``."""
    options: list[_Option] = []
    subcommands: set[str] = set()
    in_usage = False
    for raw_line in help_text.expandtabs().splitlines():
        line = raw_line.rstrip()
        stripped = line.lstrip()
        if not stripped:
            in_usage = False
            continue
        if stripped.lower().startswith("usage:"):
            in_usage = True
            continue
        indent = len(line) - len(stripped)
        if in_usage or not 1 <= indent <= _MAX_ENTRY_INDENT:
            continue

        invocation, *rest = _COLUMN_GAP_RE.split(stripped, maxsplit=1)
        help_text_part = " ".join(rest[0].split()) if rest else ""
        if invocation.startswith("-"):
            flags = _parse_flags(invocation)
            if flags:
                options.append(_Option(flags, help_text_part))
            continue
        choices = _CHOICES_RE.match(invocation)
        if choices is not None:
            subcommands.update(
                name for name in choices.group(1).split(",") if _SUBCOMMAND_RE.match(name)
            )
    return tuple(options), frozenset(subcommands)


def _parse_flags(invocation: str) -> frozenset[str]:
    """Extract flag spellings from an entry such as ``-o OUT, --output OUT``."""
    flags: set[str] = set()
    for alias in invocation.split(", "):
        tokens = alias.split()
        if not tokens:
            continue
        flag = tokens[0].split("=", 1)[0]
        if _FLAG_RE.match(flag):
            flags.add(flag)
    return frozenset(flags)


def _all_flags(options: tuple[_Option, ...]) -> frozenset[str]:
    """Return every flag spelling declared by ``options``."""
    return frozenset(flag for option in options for flag in option.flags)


def _rename_candidates(
    option: _Option,
    before_options: tuple[_Option, ...],
    after_options: tuple[_Option, ...],
    before_flags: frozenset[str],
) -> frozenset[str]:
    """Return the after-side spellings that may replace ``option``'s lost ones."""
    survivors = [after for after in after_options if after.flags & option.flags]
    if survivors:
        return survivors[0].flags if len(survivors) == 1 else frozenset()
    if not option.help:
        return frozenset()
    same_help_before = [before for before in before_options if before.help == option.help]
    same_help_after = [
        after
        for after in after_options
        if after.help == option.help and not after.flags & before_flags
    ]
    if len(same_help_before) == 1 and len(same_help_after) == 1:
        return same_help_after[0].flags
    return frozenset()


def _pair_by_kind(old: frozenset[str], new: frozenset[str]) -> dict[str, str]:
    """Pair one old with one new spelling per kind (short ``-x``, long ``--x``)."""
    pairs: dict[str, str] = {}
    for is_long in (False, True):
        old_kind = [flag for flag in old if flag.startswith("--") == is_long]
        new_kind = [flag for flag in new if flag.startswith("--") == is_long]
        if len(old_kind) == 1 and len(new_kind) == 1:
            pairs[old_kind[0]] = new_kind[0]
    return pairs
