"""Tests for the SARIF normalizer and CI gate modules."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from repo_ready.sarif_gate_l23_b07 import (
    GateResult,
    evaluate_gate,
    normalize_caps,
    parse_suppressions,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_b07 import (
    Finding,
    findings_from_sarif,
    fingerprint,
    merge_findings,
    parse_sarif,
)

TODAY = dt.date(2024, 6, 15)


def _log(tool: str = "toolA", results=None, rules=None, version: str = "2.1.0") -> dict:
    if results is None:
        results = [_result()]
    driver = {"name": tool}
    if rules is not None:
        driver["rules"] = rules
    return {"version": version, "runs": [{"tool": {"driver": driver}, "results": results}]}


def _result(
    rule: str = "R1",
    message: str = "bad thing",
    uri: str | None = "src/a.py",
    line: int | None = 3,
    level: str | None = None,
) -> dict:
    result: dict = {"ruleId": rule, "message": {"text": message}}
    if level is not None:
        result["level"] = level
    if uri is not None:
        region = {} if line is None else {"startLine": line}
        result["locations"] = [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": region}}
        ]
    return result


def _one(**kwargs) -> Finding:
    findings = findings_from_sarif(_log(results=[_result(**kwargs)]))
    assert len(findings) == 1
    return findings[0]


def _suppression(fp: str, expires: str = "2024-12-31") -> dict:
    return {"fingerprint": fp, "expires": expires, "reason": "accepted"}


# --- parsing and validation -------------------------------------------------


def test_parse_accepts_json_text_bytes_and_mapping():
    log = _log()
    text = json.dumps(log)
    assert parse_sarif(text)["version"] == "2.1.0"
    assert parse_sarif(text.encode("utf-8"))["runs"][0]["tool"]["driver"]["name"] == "toolA"
    assert parse_sarif(log)["runs"][0]["results"][0]["ruleId"] == "R1"


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        b"\xff\xfe",
        "[]",
        "42",
    ],
)
def test_parse_rejects_non_object_or_undecodable_input(bad):
    with pytest.raises(ValueError):
        parse_sarif(bad)


def test_parse_rejects_wrong_version():
    with pytest.raises(ValueError, match="unsupported SARIF version"):
        parse_sarif(_log(version="2.0.0"))


@pytest.mark.parametrize("runs", [None, [], "x", {}])
def test_parse_rejects_missing_or_empty_runs(runs):
    log = {"version": "2.1.0", "runs": runs}
    with pytest.raises(ValueError, match="runs"):
        parse_sarif(log)


def test_parse_rejects_missing_tool_driver_name():
    log = _log()
    log["runs"][0]["tool"]["driver"]["name"] = "   "
    with pytest.raises(ValueError, match="driver.name"):
        parse_sarif(log)


def test_parse_rejects_run_without_results_list():
    log = _log()
    del log["runs"][0]["results"]
    with pytest.raises(ValueError, match="results"):
        parse_sarif(log)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda r: r.pop("ruleId"), "ruleId"),
        (lambda r: r.pop("message"), "message"),
        (lambda r: r["message"].update(text=""), "message.text"),
        (lambda r: r.update(level="fatal"), "level"),
        (lambda r: r["locations"][0]["physicalLocation"]["region"].update(startLine=0), "startLine"),
        (lambda r: r["locations"][0]["physicalLocation"]["region"].update(startLine=True), "startLine"),
        (lambda r: r.update(locations="here"), "locations"),
    ],
)
def test_parse_rejects_malformed_result(mutate, match):
    result = _result()
    mutate(result)
    with pytest.raises(ValueError, match=match):
        parse_sarif(_log(results=[result]))


# --- normalization and fingerprints ----------------------------------------


def test_findings_use_result_level_then_rule_default_then_warning():
    rules = [{"id": "R1", "defaultConfiguration": {"level": "note"}}]
    log = _log(
        rules=rules,
        results=[
            _result(rule="R1", level="error"),
            _result(rule="R1", message="other"),
            _result(rule="R2", message="third"),
        ],
    )
    levels = {f.message: f.level for f in findings_from_sarif(log)}
    assert levels == {"bad thing": "error", "other": "note", "third": "warning"}


def test_path_and_line_are_normalized():
    finding = _one(uri="./src\\pkg/mod.py", line=12)
    assert finding.path == "src/pkg/mod.py"
    assert finding.line == 12
    assert finding.tools == ("toolA",)


def test_result_without_location_has_empty_path_and_zero_line():
    finding = _one(uri=None)
    assert (finding.path, finding.line) == ("", 0)


def test_location_without_region_has_zero_line():
    finding = _one(line=None)
    assert (finding.path, finding.line) == ("src/a.py", 0)


def test_fingerprint_is_stable_hex_and_depends_on_content():
    a = fingerprint("R1", "src/a.py", 3, "bad thing")
    assert a == fingerprint("R1", "src/a.py", 3, "bad thing")
    assert len(a) == 64 and set(a) <= set("0123456789abcdef")
    assert a != fingerprint("R1", "src/a.py", 4, "bad thing")
    assert a != fingerprint("R2", "src/a.py", 3, "bad thing")
    assert _one().fingerprint == a


def test_merge_deduplicates_across_tools_and_keeps_most_severe_level():
    error_run = _log(tool="alpha", results=[_result(level="error")])
    warn_run = _log(tool="beta", results=[_result(level="warning"), _result(message="solo")])
    merged = merge_findings(findings_from_sarif(error_run) + findings_from_sarif(warn_run))
    assert len(merged) == 2
    shared = next(f for f in merged if f.message == "bad thing")
    assert shared.level == "error"
    assert shared.tools == ("alpha", "beta")
    solo = next(f for f in merged if f.message == "solo")
    assert solo.tools == ("beta",)


def test_merge_is_order_independent_and_sorted_most_severe_first():
    notes = findings_from_sarif(_log(results=[_result(message="n", level="note")]))
    errors = findings_from_sarif(_log(results=[_result(message="e", level="error")]))
    forward = merge_findings(notes + errors)
    backward = merge_findings(errors + notes)
    assert forward == backward
    assert [f.level for f in forward] == ["error", "note"]


def test_merge_rejects_non_finding_items():
    with pytest.raises(TypeError):
        merge_findings(["not a finding"])


def test_merge_of_nothing_is_empty():
    assert merge_findings([]) == []


# --- suppression parsing ----------------------------------------------------


def test_parse_suppressions_validates_fields():
    fp = "a" * 64
    parsed = parse_suppressions([_suppression(fp, "2024-06-15")])
    assert parsed[0].fingerprint == fp
    assert parsed[0].expires == dt.date(2024, 6, 15)
    assert parsed[0].reason == "accepted"
    assert parse_suppressions([]) == []


@pytest.mark.parametrize(
    "entry, error",
    [
        ({"fingerprint": "ABC", "expires": "2024-01-01"}, ValueError),
        ({"fingerprint": "a" * 64, "expires": "2024-02-30"}, ValueError),
        ({"fingerprint": "a" * 64, "expires": "15/06/2024"}, ValueError),
        ({"fingerprint": "a" * 64}, ValueError),
        ({"fingerprint": "a" * 64, "expires": "2024-01-01", "reason": 5}, ValueError),
        ("not a mapping", TypeError),
    ],
)
def test_parse_suppressions_rejects_malformed_entries(entry, error):
    with pytest.raises(error):
        parse_suppressions([entry])


# --- gate evaluation --------------------------------------------------------


def _findings_with(levels: list[str]) -> list[Finding]:
    results = [_result(message=f"m{i}", level=lvl) for i, lvl in enumerate(levels)]
    return findings_from_sarif(_log(results=results))


def test_default_caps_fail_on_any_error_and_pass_without_findings():
    assert evaluate_gate([], today=TODAY).passed
    result = evaluate_gate(_findings_with(["error"]), today=TODAY)
    assert not result.passed
    assert result.level_counts == {"error": 1, "warning": 0, "note": 0}
    assert result.failures == ("error: 1 active findings exceed cap 0",)


def test_caps_pass_at_boundary_and_fail_above_it():
    findings = _findings_with(["warning", "warning", "note"])
    assert evaluate_gate(findings, caps={"warning": 2, "note": 1}, today=TODAY).passed
    failed = evaluate_gate(findings, caps={"warning": 1, "note": 1}, today=TODAY)
    assert not failed.passed
    assert failed.failures == ("warning: 2 active findings exceed cap 1",)


def test_none_cap_is_unlimited():
    findings = _findings_with(["warning"] * 3)
    assert evaluate_gate(findings, caps={"warning": None}, today=TODAY).passed


def test_live_suppression_hides_finding_from_gate():
    findings = _findings_with(["error"])
    fp = findings[0].fingerprint
    result = evaluate_gate(findings, [parse_suppressions([_suppression(fp)])[0]], today=TODAY)
    assert result.passed
    assert result.active == ()
    assert [f.fingerprint for f in result.suppressed] == [fp]
    assert result.expired == ()


def test_suppression_is_valid_on_its_expiry_date_and_expired_the_day_after():
    findings = _findings_with(["error"])
    fp = findings[0].fingerprint
    on_day = parse_suppressions([_suppression(fp, "2024-06-15")])
    assert evaluate_gate(findings, on_day, today=TODAY).passed

    after = parse_suppressions([_suppression(fp, "2024-06-14")])
    result = evaluate_gate(findings, after, today=TODAY)
    assert not result.passed
    assert len(result.active) == 1
    assert result.suppressed == ()
    assert [s.fingerprint for s in result.expired] == [fp]
    assert result.failures == (
        "error: 1 active findings exceed cap 0",
        f"expired suppression for fingerprint {fp}",
    )


def test_expired_suppression_without_matching_finding_is_reported_but_passes():
    stale = parse_suppressions([_suppression("b" * 64, "2020-01-01")])
    result = evaluate_gate(_findings_with(["warning"]), stale, today=TODAY)
    assert result.passed
    assert [s.fingerprint for s in result.expired] == ["b" * 64]
    assert result.failures == ()


def test_gate_result_shape_and_markdown_are_deterministic():
    findings = _findings_with(["error", "note"])
    result = evaluate_gate(findings, today=TODAY)
    assert isinstance(result, GateResult)
    assert [f.level for f in result.active] == ["error", "note"]
    first = render_markdown(result)
    assert first == render_markdown(evaluate_gate(findings, today=TODAY))
    assert "**Status:** FAIL" in first
    assert "| error | 1 |" in first
    assert "| note | 1 |" in first
    assert "- error: 1 active findings exceed cap 0" in first
    assert "- [error] R1 at src/a.py:3: m0 (tools: toolA)" in first
    assert "- [note] R1 at src/a.py:3: m1 (tools: toolA)" in first


def test_markdown_pass_has_no_failures_section():
    text = render_markdown(evaluate_gate([], today=TODAY))
    assert "**Status:** PASS" in text
    assert "## Failures" not in text
    assert "## Active findings" not in text


def test_evaluate_gate_rejects_bad_arguments():
    with pytest.raises(TypeError):
        evaluate_gate([], today="2024-06-15")
    with pytest.raises(TypeError):
        evaluate_gate([], today=dt.datetime(2024, 6, 15))
    with pytest.raises(TypeError):
        evaluate_gate([], [{"fingerprint": "a" * 64}], today=TODAY)


@pytest.mark.parametrize(
    "caps, error",
    [
        ({"fatal": 1}, ValueError),
        ({"error": -1}, ValueError),
        ({"error": 1.5}, ValueError),
        ({"warning": True}, ValueError),
        ([("error", 1)], TypeError),
    ],
)
def test_normalize_caps_rejects_invalid_values(caps, error):
    with pytest.raises(error):
        normalize_caps(caps)


def test_normalize_caps_fills_defaults():
    assert normalize_caps(None) == {"error": 0, "warning": None, "note": None}
    assert normalize_caps({"note": 4}) == {"error": 0, "warning": None, "note": 4}
