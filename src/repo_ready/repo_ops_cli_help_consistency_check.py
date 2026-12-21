"""Compare CLI subcommand flag definitions against documented usage blocks.

``check_cli_help_consistency(definitions, usage_blocks, options)`` works on
injected data only -- nothing is read from disk, imported or executed -- and
returns :class:`CliHelpDriftFinding` records describing drift between what a
public repo or private repo CLI defines and what its documentation shows:

- ``undocumented-subcommand``: a defined subcommand has no usage block;
- ``stale-subcommand``: a usage block documents a subcommand that is not
  defined;
- ``undocumented-flag``: a defined flag does not appear in the subcommand's
  usage block;
- ``stale-flag``: a usage block mentions a flag the subcommand does not define.

Input shape
-----------
``definitions`` maps each subcommand name to an iterable of the flags it
defines, such as ``["-v", "--verbose", "--output"]``.  Every flag must be a
single dash followed by one letter (``-v``) or a double dash followed by a
name (``--dry-run``).

``usage_blocks`` maps subcommand names to the documented usage text.  Flags
are extracted from the text as dash-prefixed tokens that start a word, so
``--out=PATH`` yields ``--out``, ``[-v|--verbose]`` yields both flags and
hyphenated prose such as ``read-only``, negative numbers such as ``-1`` and
bundled short flags such as ``-vx`` are ignored.

Options
-------
``options`` is ``None`` or a mapping with any of:

- ``ignoredFlags``: flags never reported in either direction (default
  ``("-h", "--help")``, which argument parsers add implicitly);
- ``ignoredSubcommands``: subcommand names skipped entirely.

Findings are ordered by subcommand name, then by the code order listed
above, then by flag, so the result depends only on the input.

Errors
------
``TypeError`` for wrongly typed inputs (including a bare string where an
iterable of flags is expected) and ``ValueError`` for blank subcommand names,
malformed flags or unknown option keys.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "CliHelpDriftFinding",
    "check_cli_help_consistency",
    "extract_usage_flags",
]

_OPTION_KEYS = frozenset({"ignoredFlags", "ignoredSubcommands"})
_DEFAULT_IGNORED_FLAGS = frozenset({"-h", "--help"})
_FLAG_PATTERN = re.compile(r"-[A-Za-z]|--[A-Za-z0-9][A-Za-z0-9_-]*")
_USAGE_FLAG_PATTERN = re.compile(
    r"(?<![\w-])(--[A-Za-z0-9][A-Za-z0-9_-]*|-[A-Za-z](?![\w-]))"
)


@dataclass(frozen=True)
class CliHelpDriftFinding:
    """One mismatch between CLI definitions and documented usage.

    ``flag`` is ``None`` for subcommand-level findings.
    """

    code: str
    subcommand: str
    message: str
    flag: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the finding."""
        return {
            "code": self.code,
            "subcommand": self.subcommand,
            "flag": self.flag,
            "message": self.message,
        }


def extract_usage_flags(text: str) -> frozenset[str]:
    """Return the flags mentioned in the usage block ``text``."""
    if not isinstance(text, str):
        raise TypeError(f"usage block must be a string, got {type(text).__name__}")
    return frozenset(match.group(1) for match in _USAGE_FLAG_PATTERN.finditer(text))


def check_cli_help_consistency(
    definitions: Mapping[str, Iterable[str]],
    usage_blocks: Mapping[str, str],
    options: Mapping[str, object] | None = None,
) -> list[CliHelpDriftFinding]:
    """Return the drift findings between ``definitions`` and ``usage_blocks``.

    Raises ``TypeError`` for wrongly typed inputs and ``ValueError`` for
    blank subcommand names, malformed flags or unknown option keys.
    """
    defined = _normalize_definitions(definitions)
    documented = _normalize_usage_blocks(usage_blocks)
    ignored_flags, ignored_subcommands = _normalize_options(options)

    findings: list[CliHelpDriftFinding] = []
    for subcommand in sorted(set(defined) | set(documented)):
        if subcommand in ignored_subcommands:
            continue
        if subcommand not in documented:
            findings.append(
                CliHelpDriftFinding(
                    "undocumented-subcommand",
                    subcommand,
                    "subcommand is defined but has no usage block",
                )
            )
            continue
        if subcommand not in defined:
            findings.append(
                CliHelpDriftFinding(
                    "stale-subcommand",
                    subcommand,
                    "usage block documents a subcommand that is not defined",
                )
            )
            continue
        flags = defined[subcommand] - ignored_flags
        shown = documented[subcommand] - ignored_flags
        for flag in sorted(flags - shown):
            findings.append(
                CliHelpDriftFinding(
                    "undocumented-flag",
                    subcommand,
                    f"flag '{flag}' is defined but missing from the usage block",
                    flag,
                )
            )
        for flag in sorted(shown - flags):
            findings.append(
                CliHelpDriftFinding(
                    "stale-flag",
                    subcommand,
                    f"flag '{flag}' is documented but not defined",
                    flag,
                )
            )
    return findings


def _normalize_definitions(definitions: object) -> dict[str, frozenset[str]]:
    if not isinstance(definitions, Mapping):
        raise TypeError("definitions must be a mapping")
    return {
        _check_subcommand(name): frozenset(
            _check_flag(flag) for flag in _iterable(flags, "subcommand flags")
        )
        for name, flags in definitions.items()
    }


def _normalize_usage_blocks(usage_blocks: object) -> dict[str, frozenset[str]]:
    if not isinstance(usage_blocks, Mapping):
        raise TypeError("usage_blocks must be a mapping")
    return {
        _check_subcommand(name): extract_usage_flags(text)
        for name, text in usage_blocks.items()
    }


def _normalize_options(options: object) -> tuple[frozenset[str], frozenset[str]]:
    """Return the ignored flags and the ignored subcommand names."""
    if options is None:
        return _DEFAULT_IGNORED_FLAGS, frozenset()
    if not isinstance(options, Mapping):
        raise TypeError("options must be a mapping or None")
    if set(options) - _OPTION_KEYS:
        raise ValueError("options has unknown keys")
    ignored_flags = (
        frozenset(
            _check_flag(flag) for flag in _iterable(options["ignoredFlags"], "ignoredFlags")
        )
        if "ignoredFlags" in options
        else _DEFAULT_IGNORED_FLAGS
    )
    ignored_subcommands = frozenset(
        _check_subcommand(name)
        for name in _iterable(options.get("ignoredSubcommands", ()), "ignoredSubcommands")
    )
    return ignored_flags, ignored_subcommands


def _iterable(value: object, what: str) -> list[object]:
    """Return the entries of ``value``, rejecting bare strings."""
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{what} must be an iterable, not a string")
    if not isinstance(value, Iterable):
        raise TypeError(f"{what} must be an iterable")
    return list(value)


def _check_subcommand(name: object) -> str:
    if not isinstance(name, str):
        raise TypeError(f"subcommand name must be a string, got {type(name).__name__}")
    if not name.strip():
        raise ValueError("subcommand name must not be blank")
    return name


def _check_flag(flag: object) -> str:
    if not isinstance(flag, str):
        raise TypeError(f"flag must be a string, got {type(flag).__name__}")
    if not _FLAG_PATTERN.fullmatch(flag):
        raise ValueError("flag must look like '-x' or '--name'")
    return flag
