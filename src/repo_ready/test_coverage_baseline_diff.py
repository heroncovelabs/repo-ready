"""Compare line-coverage baselines captured before and after a modernization wave.

Three report formats are understood and detected automatically from text:

* Cobertura XML (``<coverage>`` with ``<class filename=...>`` and ``<line>``),
* lcov tracefiles (``SF:`` / ``DA:line,hits`` / ``end_of_record``),
* coverage.py JSON (``{"files": {path: {"executed_lines", "missing_lines"}}}``),
  given either as text or as an already-decoded mapping.

A touched file *regresses* when its number of uncovered lines grows.  Counts
are compared rather than line numbers because modernization routinely shifts
lines; the newly uncovered line numbers are still reported for triage.  Files
missing from the before baseline start from zero uncovered lines, and files
missing from the after baseline are reported as removed and never regress.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "CoverageDelta",
    "FileCoverageDelta",
    "compare_coverage_baselines",
    "format_coverage_diff_md",
    "parse_coverage_report",
]

# path -> (covered line numbers, uncovered line numbers)
_Lines = tuple[frozenset[int], frozenset[int]]


@dataclass(frozen=True)
class FileCoverageDelta:
    """Line coverage of one file before and after the wave."""

    path: str
    before_covered: int
    before_total: int
    after_covered: int
    after_total: int
    newly_uncovered: tuple[int, ...]
    status: str  # "added", "removed", "regressed" or "ok"

    @property
    def before_uncovered(self) -> int:
        return self.before_total - self.before_covered

    @property
    def after_uncovered(self) -> int:
        return self.after_total - self.after_covered


@dataclass(frozen=True)
class CoverageDelta:
    """Per-file and aggregate coverage changes between two baselines."""

    files: tuple[FileCoverageDelta, ...]
    before_covered: int
    before_total: int
    after_covered: int
    after_total: int

    @property
    def regressions(self) -> tuple[str, ...]:
        return tuple(item.path for item in self.files if item.status == "regressed")

    @property
    def ok(self) -> bool:
        return not self.regressions


def _normalize_path(path: str) -> str:
    path = path.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    if not path:
        raise ValueError("coverage report contains an empty file path")
    return path


def _parse_count(value: object, what: str) -> int:
    try:
        number = int(str(value).strip())
    except ValueError:
        raise ValueError(f"invalid {what}: {value!r}") from None
    if number < 0:
        raise ValueError(f"invalid {what}: {value!r}")
    return number


def _merge(hits: dict[str, dict[int, int]]) -> dict[str, _Lines]:
    return {
        path: (
            frozenset(line for line, count in lines.items() if count > 0),
            frozenset(line for line, count in lines.items() if count == 0),
        )
        for path, lines in hits.items()
    }


def _record(hits: dict[str, dict[int, int]], path: str, line: int, count: int) -> None:
    lines = hits.setdefault(path, {})
    lines[line] = lines.get(line, 0) + count


def _parse_cobertura(text: str) -> dict[str, _Lines]:
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"invalid Cobertura XML: {exc}") from None
    hits: dict[str, dict[int, int]] = {}
    for cls in root.iter("class"):
        path = _normalize_path(cls.get("filename", ""))
        hits.setdefault(path, {})
        lines = cls.find("lines")
        for line in lines.iter("line") if lines is not None else ():
            number = _parse_count(line.get("number"), "Cobertura line number")
            count = _parse_count(line.get("hits"), "Cobertura hit count")
            _record(hits, path, number, count)
    return _merge(hits)


def _parse_lcov(text: str) -> dict[str, _Lines]:
    hits: dict[str, dict[int, int]] = {}
    path: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("SF:"):
            path = _normalize_path(line[3:])
            hits.setdefault(path, {})
        elif line.startswith("DA:"):
            if path is None:
                raise ValueError(f"lcov DA record outside a file: {raw!r}")
            fields = line[3:].split(",")
            if len(fields) < 2:
                raise ValueError(f"invalid lcov DA record: {raw!r}")
            number = _parse_count(fields[0], "lcov line number")
            count = _parse_count(fields[1], "lcov hit count")
            _record(hits, path, number, count)
        elif line == "end_of_record":
            path = None
    return _merge(hits)


def _parse_json(data: Mapping[str, object]) -> dict[str, _Lines]:
    files = data.get("files")
    if not isinstance(files, Mapping):
        raise ValueError('JSON coverage report needs a "files" mapping')
    result: dict[str, _Lines] = {}
    for raw_path, entry in files.items():
        if not isinstance(raw_path, str) or not isinstance(entry, Mapping):
            raise ValueError(f"invalid JSON coverage entry for {raw_path!r}")
        executed = {_parse_count(n, "JSON line number") for n in entry.get("executed_lines", ())}
        missing = {_parse_count(n, "JSON line number") for n in entry.get("missing_lines", ())}
        path = _normalize_path(raw_path)
        covered, uncovered = result.get(path, (frozenset(), frozenset()))
        covered = covered | executed
        result[path] = (covered, (uncovered | missing) - covered)
    return result


def parse_coverage_report(report: str | Mapping[str, object]) -> dict[str, _Lines]:
    """Return ``{path: (covered_lines, uncovered_lines)}`` for a coverage report."""
    if isinstance(report, Mapping):
        return _parse_json(report)
    if not isinstance(report, str):
        raise TypeError("coverage report must be a string or a mapping")
    text = report.lstrip()
    if text.startswith("<"):
        return _parse_cobertura(text)
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON coverage report: {exc}") from None
        return _parse_json(data)
    return _parse_lcov(text)


def compare_coverage_baselines(
    before: str | Mapping[str, object],
    after: str | Mapping[str, object],
    touched: Iterable[str] | None = None,
) -> CoverageDelta:
    """Diff two coverage reports; only ``touched`` files (default: all) may regress."""
    old = parse_coverage_report(before)
    new = parse_coverage_report(after)
    touched_set = None if touched is None else {_normalize_path(p) for p in touched}

    files = []
    for path in sorted(old.keys() | new.keys()):
        old_covered, old_uncovered = old.get(path, (frozenset(), frozenset()))
        new_covered, new_uncovered = new.get(path, (frozenset(), frozenset()))
        is_touched = touched_set is None or path in touched_set
        if path not in new:
            status = "removed"
        elif is_touched and len(new_uncovered) > len(old_uncovered):
            status = "regressed"
        elif path not in old:
            status = "added"
        else:
            status = "ok"
        files.append(
            FileCoverageDelta(
                path=path,
                before_covered=len(old_covered),
                before_total=len(old_covered) + len(old_uncovered),
                after_covered=len(new_covered),
                after_total=len(new_covered) + len(new_uncovered),
                newly_uncovered=tuple(sorted(new_uncovered - old_uncovered)),
                status=status,
            )
        )
    return CoverageDelta(
        files=tuple(files),
        before_covered=sum(item.before_covered for item in files),
        before_total=sum(item.before_total for item in files),
        after_covered=sum(item.after_covered for item in files),
        after_total=sum(item.after_total for item in files),
    )


def _percent(covered: int, total: int) -> float | None:
    return None if total == 0 else covered * 100 / total


def _cell(covered: int, total: int) -> str:
    percent = _percent(covered, total)
    if percent is None:
        return "n/a"
    return f"{percent:.2f}% ({covered}/{total})"


def _delta_cell(before: float | None, after: float | None) -> str:
    if before is None or after is None:
        return "n/a"
    return f"{after - before:+.2f}"


def _row(label: str, b_cov: int, b_tot: int, a_cov: int, a_tot: int, status: str) -> str:
    uncovered_delta = (a_tot - a_cov) - (b_tot - b_cov)
    delta = _delta_cell(_percent(b_cov, b_tot), _percent(a_cov, a_tot))
    return (
        f"| {label} | {_cell(b_cov, b_tot)} | {_cell(a_cov, a_tot)} "
        f"| {delta} | {uncovered_delta:+d} | {status} |"
    )


def format_coverage_diff_md(delta: CoverageDelta) -> str:
    """Render ``delta`` as a deterministic Markdown report."""
    lines = ["## Coverage baseline diff", ""]
    if delta.ok:
        lines.append("**Status:** PASS - no uncovered regressions in touched files")
    else:
        lines.append(f"**Status:** FAIL - {len(delta.regressions)} touched file(s) regressed")
    lines += [
        "",
        "| File | Before | After | Delta (pp) | Uncovered Δ | Status |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in delta.files:
        label = "`" + item.path.replace("|", "\\|") + "`"
        lines.append(
            _row(
                label,
                item.before_covered,
                item.before_total,
                item.after_covered,
                item.after_total,
                item.status,
            )
        )
    lines.append(
        _row(
            "**Total**",
            delta.before_covered,
            delta.before_total,
            delta.after_covered,
            delta.after_total,
            "ok" if delta.ok else "regressed",
        )
    )
    regressed = [item for item in delta.files if item.status == "regressed"]
    if regressed:
        lines += ["", "### Regressions", ""]
        for item in regressed:
            newly = ", ".join(str(n) for n in item.newly_uncovered)
            lines.append(
                f"- `{item.path}`: uncovered lines {item.before_uncovered} -> "
                f"{item.after_uncovered}; newly uncovered: {newly}"
            )
    return "\n".join(lines) + "\n"


def test_compare_detects_lcov_regression() -> None:
    before = "SF:a.py\nDA:1,1\nDA:2,1\nend_of_record\n"
    after = "SF:a.py\nDA:1,1\nDA:2,0\nend_of_record\n"
    delta = compare_coverage_baselines(before, after)
    assert delta.regressions == ("a.py",)
    assert delta.files[0].newly_uncovered == (2,)
    assert "FAIL" in format_coverage_diff_md(delta)


def test_compare_identical_reports_pass() -> None:
    report = {"files": {"a.py": {"executed_lines": [1], "missing_lines": []}}}
    delta = compare_coverage_baselines(report, report)
    assert delta.ok
    assert "| `a.py` | 100.00% (1/1) | 100.00% (1/1) | +0.00 | +0 | ok |" in (
        format_coverage_diff_md(delta)
    )
