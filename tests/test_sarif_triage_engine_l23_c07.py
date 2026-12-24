import datetime as dt
import json

import pytest

from repo_ready.sarif_gate_l23_c07 import (
    GateConfigError,
    evaluate_gate,
    parse_date,
    parse_suppressions,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_c07 import (
    Finding,
    SarifError,
    fingerprint_of,
    merge_findings,
    parse_sarif,
)

TODAY = dt.date(2024, 6, 15)


def _log(tool="toolA", results=None, version="2.1.0", runs=None):
    if runs is None:
        runs = [{"tool": {"driver": {"name": tool}}, "results": results or []}]
    return {"version": version, "runs": runs}


def _result(rule="R1", text="bad thing", level=None, path="src/a.py", line=None):
    res = {"ruleId": rule, "message": {"text": text}}
    if level is not None:
        res["level"] = level
    if path is not None:
        phys = {"artifactLocation": {"uri": path}}
        if line is not None:
            phys["region"] = {"startLine": line}
        res["locations"] = [{"physicalLocation": phys}]
    return res


def _finding(tool="toolA", rule="R1", level="warning", message="m", path="a.py", line=None):
    return Finding(
        tool=tool,
        rule_id=rule,
        level=level,
        message=message,
        path=path,
        line=line,
        fingerprint=fingerprint_of(rule, path, message),
    )


# ---- parsing -------------------------------------------------------------


def test_parse_basic_result_fields():
    log = _log(results=[_result(level="error", line=7)])
    (f,) = parse_sarif(log)
    assert f.tool == "toolA"
    assert f.rule_id == "R1"
    assert f.level == "error"
    assert f.message == "bad thing"
    assert f.path == "src/a.py"
    assert f.line == 7
    assert f.fingerprint == fingerprint_of("R1", "src/a.py", "bad thing")
    assert len(f.fingerprint) == 64


def test_parse_json_text_and_bytes_agree():
    text = json.dumps(_log(results=[_result()]))
    assert parse_sarif(text) == parse_sarif(text.encode("utf-8"))


def test_default_level_is_warning_and_missing_location_is_empty():
    (f,) = parse_sarif(_log(results=[_result(path=None)]))
    assert f.level == "warning"
    assert f.path == ""
    assert f.line is None


def test_fingerprint_ignores_line_number():
    a = parse_sarif(_log(results=[_result(line=3)]))[0]
    b = parse_sarif(_log(results=[_result(line=90)]))[0]
    assert a.fingerprint == b.fingerprint
    assert a.line == 3 and b.line == 90


def test_parse_multiple_runs_keep_order():
    log = _log(runs=[
        {"tool": {"driver": {"name": "first"}}, "results": [_result(rule="A")]},
        {"tool": {"driver": {"name": "second"}}, "results": [_result(rule="B")]},
    ])
    findings = parse_sarif(log)
    assert [(f.tool, f.rule_id) for f in findings] == [("first", "A"), ("second", "B")]


def test_run_without_results_yields_nothing():
    assert parse_sarif(_log(runs=[{"tool": {"driver": {"name": "t"}}}])) == []


# ---- malformed input fails closed ------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        "{not json",
        "[]",
        json.dumps({"version": "2.0.0", "runs": [{"tool": {"driver": {"name": "t"}}}]}),
        json.dumps({"runs": []}),
        json.dumps({"version": "2.1.0", "runs": []}),
        json.dumps({"version": "2.1.0", "runs": "nope"}),
    ],
)
def test_invalid_log_structure_raises(bad):
    with pytest.raises(SarifError):
        parse_sarif(bad)


def test_invalid_utf8_bytes_raise():
    with pytest.raises(SarifError):
        parse_sarif(b"\xff\xfe\x00")


def test_unsupported_source_type_raises_type_error():
    with pytest.raises(TypeError):
        parse_sarif(42)


@pytest.mark.parametrize(
    "runs",
    [
        [{"results": []}],
        [{"tool": {"driver": {}}, "results": []}],
        [{"tool": {"driver": {"name": "  "}}, "results": []}],
        [{"tool": {"driver": {"name": "t"}}, "results": "x"}],
        ["not-a-run"],
    ],
)
def test_malformed_run_raises(runs):
    with pytest.raises(SarifError):
        parse_sarif(_log(runs=runs))


@pytest.mark.parametrize(
    "result",
    [
        {"message": {"text": "x"}},
        {"ruleId": "", "message": {"text": "x"}},
        {"ruleId": "R1"},
        {"ruleId": "R1", "message": {"text": ""}},
        {"ruleId": "R1", "message": {"text": "x"}, "level": "fatal"},
        {"ruleId": "R1", "message": {"text": "x"}, "locations": "here"},
        {"ruleId": "R1", "message": {"text": "x"}, "locations": [{"physicalLocation": {"region": {"startLine": 0}}}]},
        {"ruleId": "R1", "message": {"text": "x"}, "locations": [{"physicalLocation": {"region": {"startLine": True}}}]},
        "not-a-result",
    ],
)
def test_malformed_result_raises(result):
    with pytest.raises(SarifError):
        parse_sarif(_log(results=[result]))


# ---- merging / deduplication -------------------------------------------------


def test_same_finding_from_two_tools_merges():
    a = _finding(tool="alpha", level="warning", line=10)
    b = _finding(tool="beta", level="error", line=4)
    (m,) = merge_findings([a, b])
    assert m.tools == ("alpha", "beta")
    assert m.level == "error"
    assert m.line == 4
    assert m.fingerprint == a.fingerprint


def test_distinct_findings_are_not_merged():
    merged = merge_findings([_finding(rule="R1"), _finding(rule="R2")])
    assert [m.rule_id for m in merged] == ["R1", "R2"]


def test_merge_rejects_non_finding():
    with pytest.raises(TypeError):
        merge_findings([{"rule": "x"}])


def test_merge_of_empty_is_empty():
    assert merge_findings([]) == []


# ---- suppression parsing -----------------------------------------------------


def test_parse_date_valid_and_invalid():
    assert parse_date("2024-02-29") == dt.date(2024, 2, 29)
    for bad in ["2024-13-01", "2023-02-29", "2024/01/01", "", None, 20240101]:
        with pytest.raises(GateConfigError):
            parse_date(bad)


def test_parse_suppressions_validates_entries():
    fp = "a" * 64
    (s,) = parse_suppressions([{"fingerprint": fp, "expires": "2025-01-01", "reason": " ok "}])
    assert s.fingerprint == fp
    assert s.expires == dt.date(2025, 1, 1)
    assert s.reason == "ok"
    with pytest.raises(GateConfigError):
        parse_suppressions([{"fingerprint": "XYZ", "expires": "2025-01-01"}])
    with pytest.raises(GateConfigError):
        parse_suppressions([{"fingerprint": fp, "expires": "soon"}])
    with pytest.raises(GateConfigError):
        parse_suppressions("nope")


# ---- gate: suppression active vs expired -------------------------------------


def test_active_suppression_hides_finding():
    f = _finding(level="error")
    s = parse_suppressions([{"fingerprint": f.fingerprint, "expires": "2024-06-15"}])
    result = evaluate_gate([f], s, caps={"error": 0}, today=TODAY)
    assert result.passed is True
    assert result.active == ()
    assert len(result.suppressed) == 1
    assert result.expired == ()


def test_expired_suppression_makes_finding_active_and_fails_gate():
    f = _finding(level="error")
    s = parse_suppressions([{"fingerprint": f.fingerprint, "expires": "2024-06-14"}])
    result = evaluate_gate([f], s, caps={"error": 0}, today=TODAY)
    assert result.passed is False
    assert len(result.active) == 1
    assert result.suppressed == ()
    assert len(result.expired) == 1
    assert result.violations == ("error: 1 active finding(s) exceed cap 0",)


def test_no_caps_means_unlimited():
    findings = [_finding(rule="R1"), _finding(rule="R2", level="error")]
    result = evaluate_gate(findings, today=TODAY)
    assert result.passed is True
    assert result.counts == {"error": 1, "warning": 1, "note": 0}


# ---- gate: thresholds -----------------------------------------------------------


@pytest.mark.parametrize(
    "caps, expected",
    [
        ({"error": 1}, True),
        ({"error": 0}, False),
        ({"warning": 0}, False),
        ({"warning": 1, "error": 1}, True),
        ({"note": 0}, True),
    ],
)
def test_threshold_boundaries(caps, expected):
    findings = [_finding(rule="E", level="error"), _finding(rule="W", level="warning")]
    assert evaluate_gate(findings, caps=caps, today=TODAY).passed is expected


def test_counts_for_findings_at_exact_cap_pass():
    findings = [_finding(rule=f"W{i}", level="warning") for i in range(3)]
    assert evaluate_gate(findings, caps={"warning": 3}, today=TODAY).passed is True
    assert evaluate_gate(findings, caps={"warning": 2}, today=TODAY).passed is False


def test_invalid_caps_raise():
    for caps in [{"fatal": 1}, {"error": -1}, {"error": True}, {"error": "2"}]:
        with pytest.raises(GateConfigError):
            evaluate_gate([], caps=caps, today=TODAY)


def test_invalid_today_raises():
    with pytest.raises(GateConfigError):
        evaluate_gate([], today="2024-06-15")


# ---- markdown ----------------------------------------------------------------


def test_markdown_is_deterministic_and_reports_status():
    f = _finding(rule="R1", level="error", line=5)
    result = evaluate_gate([f], caps={"error": 0}, today=TODAY)
    text = render_markdown(result)
    assert text == render_markdown(result)
    assert text.startswith("# SARIF gate: FAIL\n")
    assert "| error | 1 |" in text
    assert "- [error] R1 at a.py:5: m (tools: toolA)" in text


def test_markdown_pass_has_no_violations_section():
    result = evaluate_gate([], today=TODAY)
    text = render_markdown(result)
    assert text.startswith("# SARIF gate: PASS\n")
    assert "## Violations" not in text
    assert "## Active findings" not in text
