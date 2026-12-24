"""Tests for the SARIF normalizer and the merge/suppress/gate pipeline."""

from __future__ import annotations

import json
from datetime import date

import pytest

from repo_ready.sarif_gate_l23_b07 import (
    evaluate_gate,
    merge_findings,
    parse_suppressions,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_b07 import (
    Finding,
    SarifError,
    fingerprint_for,
    parse_sarif,
)

TODAY = date(2024, 6, 1)
FP_A = "a" * 64
FP_B = "b" * 64


def _log(tool: str = "linter", results: list | None = None, rules: list | None = None) -> dict:
    driver: dict = {"name": tool}
    if rules is not None:
        driver["rules"] = rules
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": driver}, "results": results or []}],
    }


def _result(rule: str = "R1", message: str = "bad", level: str | None = "error", path: str = "a.py", line: int | None = 3) -> dict:
    item: dict = {"ruleId": rule, "message": {"text": message}}
    if level is not None:
        item["level"] = level
    if path:
        region = {} if line is None else {"startLine": line}
        item["locations"] = [
            {"physicalLocation": {"artifactLocation": {"uri": path}, "region": region}}
        ]
    return item


def _finding(tool: str, level: str = "error", message: str = "bad", path: str = "a.py") -> Finding:
    return Finding(
        tool=tool,
        rule_id="R1",
        level=level,
        message=message,
        path=path,
        line=1,
        fingerprint=fingerprint_for("R1", path, message),
    )


# --- parsing -----------------------------------------------------------------


def test_parse_json_text_returns_normalized_findings() -> None:
    doc = _log(results=[_result(line=7, path="./src/a.py")])
    findings = parse_sarif(json.dumps(doc))
    assert len(findings) == 1
    f = findings[0]
    assert (f.tool, f.rule_id, f.level, f.message) == ("linter", "R1", "error", "bad")
    assert (f.path, f.line) == ("src/a.py", 7)
    assert f.fingerprint == fingerprint_for("R1", "src/a.py", "bad")


def test_parse_accepts_bytes_and_mapping() -> None:
    doc = _log(results=[_result()])
    assert len(parse_sarif(json.dumps(doc).encode())) == 1
    assert len(parse_sarif(doc)) == 1


def test_parse_empty_results_returns_empty_list() -> None:
    assert parse_sarif(_log()) == []


def test_missing_level_uses_rule_default_then_warning() -> None:
    rules = [{"id": "R1", "defaultConfiguration": {"level": "note"}}]
    doc = _log(results=[_result(level=None)], rules=rules)
    assert parse_sarif(doc)[0].level == "note"
    doc = _log(results=[_result(level=None)])
    assert parse_sarif(doc)[0].level == "warning"


def test_rule_index_resolves_rule_id() -> None:
    rules = [{"id": "R9"}]
    result = {"ruleIndex": 0, "message": {"text": "m"}}
    assert parse_sarif(_log(results=[result], rules=rules))[0].rule_id == "R9"


def test_result_without_location_has_empty_path_and_zero_line() -> None:
    doc = _log(results=[{"ruleId": "R1", "message": {"text": "m"}, "level": "note"}])
    f = parse_sarif(doc)[0]
    assert (f.path, f.line, f.level) == ("", 0, "note")


def test_fingerprint_ignores_line_and_tool() -> None:
    one = parse_sarif(_log("alpha", results=[_result(line=1)]))[0]
    two = parse_sarif(_log("beta", results=[_result(line=99)]))[0]
    assert one.fingerprint == two.fingerprint


def test_fingerprint_changes_with_message() -> None:
    one = parse_sarif(_log(results=[_result(message="x")]))[0]
    two = parse_sarif(_log(results=[_result(message="y")]))[0]
    assert one.fingerprint != two.fingerprint


# --- malformed SARIF ---------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "{not json",
        "[]",
        "42",
    ],
)
def test_non_object_or_invalid_json_fails_closed(source: str) -> None:
    with pytest.raises(SarifError):
        parse_sarif(source)


@pytest.mark.parametrize("version", [None, "2.0.0", 2.1])
def test_wrong_version_fails(version) -> None:
    doc = _log()
    doc["version"] = version
    with pytest.raises(SarifError):
        parse_sarif(doc)


@pytest.mark.parametrize("runs", [None, [], {}, "x"])
def test_missing_or_empty_runs_fails(runs) -> None:
    doc = _log()
    doc["runs"] = runs
    with pytest.raises(SarifError):
        parse_sarif(doc)


def test_missing_driver_name_fails() -> None:
    doc = _log()
    doc["runs"][0]["tool"]["driver"] = {}
    with pytest.raises(SarifError):
        parse_sarif(doc)


def test_missing_rule_id_fails() -> None:
    doc = _log(results=[{"message": {"text": "m"}}])
    with pytest.raises(SarifError):
        parse_sarif(doc)


def test_blank_message_text_fails() -> None:
    doc = _log(results=[{"ruleId": "R1", "message": {"text": "  "}}])
    with pytest.raises(SarifError):
        parse_sarif(doc)


def test_unknown_level_fails() -> None:
    with pytest.raises(SarifError):
        parse_sarif(_log(results=[_result(level="critical")]))


@pytest.mark.parametrize("start", [0, -1, "3", True])
def test_invalid_start_line_fails(start) -> None:
    doc = _log(results=[_result()])
    doc["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"] = {
        "startLine": start
    }
    with pytest.raises(SarifError):
        parse_sarif(doc)


def test_ruleindex_out_of_range_fails() -> None:
    doc = _log(results=[{"ruleIndex": 5, "message": {"text": "m"}}], rules=[{"id": "R1"}])
    with pytest.raises(SarifError):
        parse_sarif(doc)


# --- merging -----------------------------------------------------------------


def test_merge_deduplicates_across_tools_keeping_worst_level() -> None:
    run_a = [_finding("alpha", level="warning")]
    run_b = [_finding("beta", level="error"), _finding("beta", level="note", message="other")]
    merged = merge_findings([run_a, run_b])
    assert len(merged) == 2
    same = [m for m in merged if m.message == "bad"][0]
    assert same.level == "error"
    assert same.tools == ("alpha", "beta")
    assert sorted(m.fingerprint for m in merged) == [m.fingerprint for m in merged]


def test_merge_rejects_non_finding_items() -> None:
    with pytest.raises(ValueError):
        merge_findings([[{"ruleId": "R1"}]])


def test_merge_rejects_non_iterable() -> None:
    with pytest.raises(TypeError):
        merge_findings(None)


# --- suppressions ------------------------------------------------------------


def test_parse_suppressions_validates_fields() -> None:
    parsed = parse_suppressions([{"fingerprint": FP_A, "expires": "2024-12-31", "reason": " ok "}])
    assert parsed[0].expires == date(2024, 12, 31)
    assert parsed[0].reason == "ok"


@pytest.mark.parametrize(
    "entry",
    [
        {"fingerprint": "xyz", "expires": "2024-12-31"},
        {"fingerprint": FP_A.upper(), "expires": "2024-12-31"},
        {"fingerprint": FP_A, "expires": "2024-02-30"},
        {"fingerprint": FP_A, "expires": "31/12/2024"},
        {"fingerprint": FP_A},
        {"fingerprint": FP_A, "expires": "2024-12-31", "reason": 5},
        "not-a-mapping",
    ],
)
def test_parse_suppressions_rejects_malformed(entry) -> None:
    with pytest.raises(SarifError):
        parse_suppressions([entry])


def test_parse_suppressions_requires_list() -> None:
    with pytest.raises(TypeError):
        parse_suppressions({"fingerprint": FP_A})


# --- gate --------------------------------------------------------------------


def _suppress(fp: str, expires: str) -> list:
    return parse_suppressions([{"fingerprint": fp, "expires": expires}])


def test_gate_passes_with_no_findings() -> None:
    result = evaluate_gate([], [], today=TODAY)
    assert result.passed is True
    assert result.active == ()
    assert result.level_counts == {"error": 0, "warning": 0, "note": 0, "none": 0}


def test_live_suppression_hides_finding() -> None:
    finding = _finding("alpha")
    result = evaluate_gate(
        [[finding]], _suppress(finding.fingerprint, "2024-06-01"), today=TODAY
    )
    assert result.passed is True
    assert len(result.suppressed) == 1
    assert result.active == ()
    assert result.expired == ()


def test_expired_suppression_makes_finding_active_and_fails() -> None:
    finding = _finding("alpha")
    result = evaluate_gate(
        [[finding]], _suppress(finding.fingerprint, "2024-05-31"), today=TODAY
    )
    assert result.passed is False
    assert result.suppressed == ()
    assert [f.fingerprint for f in result.active] == [finding.fingerprint]
    assert result.expired == (finding.fingerprint,)
    assert result.level_counts["error"] == 1
    assert any("expired suppression" in reason for reason in result.failures)


def test_unrelated_expired_suppression_does_not_fail_gate() -> None:
    result = evaluate_gate([[]], _suppress(FP_B, "2020-01-01"), today=TODAY)
    assert result.passed is True
    assert result.expired == (FP_B,)


def test_suppression_expiring_today_is_still_live() -> None:
    finding = _finding("alpha")
    result = evaluate_gate([[finding]], _suppress(finding.fingerprint, "2024-06-01"), today=TODAY)
    assert result.passed is True


@pytest.mark.parametrize(
    ("cap", "findings", "passed"),
    [
        (0, 1, False),
        (1, 1, True),
        (1, 2, False),
    ],
)
def test_error_cap_thresholds(cap: int, findings: int, passed: bool) -> None:
    items = [_finding("alpha", message=f"m{i}") for i in range(findings)]
    result = evaluate_gate([items], [], today=TODAY, caps={"error": cap})
    assert result.passed is passed
    assert result.level_counts["error"] == findings


def test_warning_cap_ignores_errors_and_none_means_uncapped() -> None:
    items = [_finding("alpha", level="error", message="e"), _finding("alpha", level="warning", message="w")]
    assert evaluate_gate([items], [], today=TODAY, caps={"warning": 0}).passed is False
    assert evaluate_gate([items], [], today=TODAY, caps={"warning": None}).passed is True


def test_invalid_caps_rejected() -> None:
    with pytest.raises(ValueError):
        evaluate_gate([], [], today=TODAY, caps={"critical": 1})
    with pytest.raises(ValueError):
        evaluate_gate([], [], today=TODAY, caps={"error": -1})
    with pytest.raises(ValueError):
        evaluate_gate([], [], today=TODAY, caps={"error": True})


def test_evaluate_gate_rejects_non_date_today() -> None:
    with pytest.raises(TypeError):
        evaluate_gate([], [], today="2024-06-01")


def test_markdown_summary_is_deterministic() -> None:
    items = [_finding("alpha", message="m1"), _finding("beta", level="note", message="m2")]
    first = evaluate_gate([items], [], today=TODAY, caps={"error": 0})
    second = evaluate_gate([list(reversed(items))], [], today=TODAY, caps={"error": 0})
    assert first.markdown == second.markdown
    assert "**Status:** FAIL" in first.markdown
    assert "| error | 1 |" in first.markdown
    assert first.markdown == render_markdown(first)


def test_markdown_pass_status() -> None:
    result = evaluate_gate([[]], [], today=TODAY)
    assert "**Status:** PASS" in result.markdown
