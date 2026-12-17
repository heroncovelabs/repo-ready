"""Baseline ratchet: fail CI only on findings that are new since a baseline.

Legacy repositories often carry many existing findings.  A baseline records
them once (``build_baseline``) and later runs compare against it
(``diff_against_baseline``) so only regressions are reported, while fixed
findings show up as resolved and can be dropped from the next baseline.

Findings may be :class:`repo_ready.models.Finding`,
:class:`repo_ready.hermetic.HermeticFinding`, any object with similar
attributes, or a mapping with the same keys.  A fingerprint is derived from
the rule identifier, the repository-relative paths involved, and the message.
Line and column numbers and severity are deliberately excluded so unrelated
edits that shift code, or re-classification of an existing finding, do not
count as regressions.

The baseline stores only SHA-256 fingerprints and occurrence counts, never
messages or paths, so it cannot leak secrets that a finding message may quote.
Error messages name the offending field but never echo its value.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath
from typing import Any

BASELINE_VERSION = 1

_RULE_FIELDS = ("rule_id", "id", "rule", "check_id")
_PATH_FIELDS = ("relpath", "path", "file")
_LINE_SUFFIX_RE = re.compile(r"(?::\d+)+$")
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


def fingerprint_finding(finding: object) -> str:
    """Return a stable SHA-256 hex fingerprint identifying ``finding``.

    The fingerprint covers the rule identifier (``rule_id``, ``id``, ``rule``
    or ``check_id``), the normalized paths from ``relpath``/``path``/``file``
    and ``evidence`` (with ``:line[:column]`` suffixes removed), and the
    message.  Raises ``TypeError`` when a field has an unsupported type and
    ``ValueError`` when no rule identifier is present.
    """
    rule = ""
    for name in _RULE_FIELDS:
        rule = _text_field(finding, name)
        if rule:
            break
    if not rule:
        raise ValueError("finding has no rule identifier")

    paths = {_normalize_path(_text_field(finding, name)) for name in _PATH_FIELDS}
    paths.update(_normalize_path(item) for item in _evidence(finding))
    paths.discard("")

    canonical = json.dumps(
        {
            "message": _text_field(finding, "message"),
            "paths": sorted(paths),
            "rule": rule,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_baseline(findings: Iterable[object]) -> dict[str, Any]:
    """Return a JSON-serializable baseline recording every finding.

    The result has the shape ``{"version": 1, "fingerprints": {fp: count}}``
    with fingerprints in sorted order, so equal inputs always serialize to
    identical bytes regardless of finding order.
    """
    counts = Counter(fingerprint_finding(finding) for finding in _as_list(findings))
    return {
        "version": BASELINE_VERSION,
        "fingerprints": {fp: counts[fp] for fp in sorted(counts)},
    }


def diff_against_baseline(
    current_findings: Iterable[object], baseline: Mapping[str, Any]
) -> dict[str, Any]:
    """Compare ``current_findings`` against a baseline from :func:`build_baseline`.

    Fingerprints are matched as multisets: if the baseline holds ``n``
    occurrences of a fingerprint and the current run has ``m``, then
    ``min(n, m)`` are unchanged, ``m - n`` (if positive) are new and
    ``n - m`` (if positive) are resolved.

    Returns a dict with:

    - ``new_findings``: list of the current finding objects not covered by the
      baseline, ordered by fingerprint then input order;
    - ``resolved_findings``: sorted list of baseline fingerprints no longer
      present, repeated once per resolved occurrence;
    - ``unchanged_count``: number of current findings covered by the baseline.

    Raises ``ValueError`` (or ``TypeError``) for a malformed baseline.
    """
    remaining = Counter(_validate_baseline(baseline))
    keyed = sorted(
        (
            (fingerprint_finding(finding), index, finding)
            for index, finding in enumerate(_as_list(current_findings))
        ),
        key=lambda item: (item[0], item[1]),
    )

    new_findings: list[object] = []
    unchanged_count = 0
    for fingerprint, _, finding in keyed:
        if remaining[fingerprint] > 0:
            remaining[fingerprint] -= 1
            unchanged_count += 1
        else:
            new_findings.append(finding)

    resolved_findings = [
        fingerprint
        for fingerprint in sorted(remaining)
        for _ in range(remaining[fingerprint])
    ]
    return {
        "new_findings": new_findings,
        "resolved_findings": resolved_findings,
        "unchanged_count": unchanged_count,
    }


def _as_list(findings: Iterable[object]) -> list[object]:
    if findings is None or isinstance(findings, (str, bytes, Mapping)):
        raise TypeError("findings must be an iterable of findings")
    try:
        return list(findings)
    except TypeError:
        raise TypeError("findings must be an iterable of findings") from None


def _validate_baseline(baseline: Mapping[str, Any]) -> dict[str, int]:
    if not isinstance(baseline, Mapping):
        raise TypeError("baseline must be a mapping")
    if baseline.get("version") != BASELINE_VERSION:
        raise ValueError(f"unsupported baseline version; expected {BASELINE_VERSION}")
    fingerprints = baseline.get("fingerprints")
    if not isinstance(fingerprints, Mapping):
        raise ValueError("baseline 'fingerprints' must be a mapping")
    validated: dict[str, int] = {}
    for fingerprint, count in fingerprints.items():
        if not isinstance(fingerprint, str) or not _FINGERPRINT_RE.match(fingerprint):
            raise ValueError("baseline contains an invalid fingerprint")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("baseline counts must be positive integers")
        validated[fingerprint] = count
    return validated


def _field(finding: object, name: str) -> object:
    if isinstance(finding, Mapping):
        return finding.get(name)
    return getattr(finding, name, None)


def _text_field(finding: object, name: str) -> str:
    value = _field(finding, name)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError(f"finding field {name!r} must be a string")
    return value.strip()


def _evidence(finding: object) -> list[str]:
    evidence = _field(finding, "evidence")
    if evidence is None:
        return []
    if isinstance(evidence, str):
        evidence = (evidence,)
    elif isinstance(evidence, (bytes, Mapping)) or not isinstance(evidence, Iterable):
        raise TypeError("finding field 'evidence' must be a string or sequence of strings")
    items = list(evidence)
    if not all(isinstance(item, str) for item in items):
        raise TypeError("finding field 'evidence' must be a string or sequence of strings")
    return items


def _normalize_path(path: str) -> str:
    path = _LINE_SUFFIX_RE.sub("", path.strip()).replace("\\", "/")
    if not path:
        return ""
    return PurePosixPath(path).as_posix()
