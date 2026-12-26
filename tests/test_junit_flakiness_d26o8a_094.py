import json
from fractions import Fraction

import pytest

from repo_ready.junit_flakiness_d26o8a_094 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    UnsafeXMLError,
    aggregate_runs,
    analyze_reports,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(**cases: str) -> str:
    """Build a JUnit report; each kwarg maps a test name to its outcome."""
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
    }
    testcases = "".join(
        f"<testcase classname='pkg' name='{name}' time='1.0'>{body[outcome]}</testcase>"
        for name, outcome in cases.items()
    )
    return f"<testsuites><testsuite name='s'>{testcases}</testsuite></testsuites>"


def _by_id(results):
    return {result.test_id: result for result in results}


def test_parse_outcomes_and_durations():
    xml = (
        "<?xml version='1.0'?><testsuite name='s'>"
        "<testcase classname='a' name='ok' time='0.25'/>"
        "<testcase classname='a' name='bad'><error/></testcase>"
        "<testcase name='skip'><skipped/></testcase>"
        "</testsuite>"
    )
    assert parse_junit_xml(xml) == (
        CaseResult("a.ok", PASSED, 0.25),
        CaseResult("a.bad", FAILED, 0.0),
        CaseResult("skip", SKIPPED, 0.0),
    )


@pytest.mark.parametrize(
    "xml",
    [
        "<testsuites/>",
        "<testsuites><testsuite name='empty' tests='0'/></testsuites>",
        "<testsuite name='empty'></testsuite>",
    ],
)
def test_empty_suites(xml):
    assert parse_junit_xml(xml) == ()
    results = analyze_reports([xml, xml])
    assert results == ()
    assert json.loads(render_json(results))["tests"] == []
    assert "_no tests_" in render_markdown(results)


@pytest.mark.parametrize(
    "xml",
    [
        '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
        "<!doctype testsuites SYSTEM 'file:///etc/passwd'><testsuites/>",
        '<testsuites><!ENTITY x "y"></testsuites>',
    ],
)
def test_rejects_doctype_and_entity(xml):
    with pytest.raises(UnsafeXMLError):
        parse_junit_xml(xml)
    with pytest.raises(UnsafeXMLError):
        analyze_reports([_report(a=PASSED), xml])


def test_rejects_malformed_and_non_junit():
    with pytest.raises(ValueError, match="malformed"):
        parse_junit_xml("<testsuites>")
    with pytest.raises(ValueError, match="root"):
        parse_junit_xml("<html/>")
    with pytest.raises(ValueError, match="time"):
        parse_junit_xml("<testsuite><testcase name='t' time='abc'/></testsuite>")
    with pytest.raises(TypeError):
        parse_junit_xml(b"<testsuites/>")


def test_multi_run_transitions():
    runs = [
        _report(steady=PASSED, broken=FAILED, regress=PASSED, flap=PASSED, fixed=FAILED),
        _report(steady=PASSED, broken=FAILED, regress=PASSED, flap=FAILED, fixed=FAILED),
        _report(steady=PASSED, broken=FAILED, regress=FAILED, flap=PASSED, fixed=PASSED),
        _report(steady=PASSED, broken=FAILED, regress=FAILED, flap=FAILED, fixed=PASSED),
    ]
    results = _by_id(analyze_reports(runs))

    assert results["pkg.steady"].classification == "stable_pass"
    assert results["pkg.steady"].pass_rate == Fraction(1)
    assert results["pkg.broken"].classification == "stable_fail"
    assert results["pkg.broken"].pass_rate == Fraction(0)
    assert results["pkg.regress"].classification == "newly_regressed"
    assert results["pkg.regress"].flips == 1
    assert results["pkg.flap"].classification == "flaky"
    assert results["pkg.flap"].flips == 3
    assert results["pkg.flap"].history == (PASSED, FAILED, PASSED, FAILED)
    assert results["pkg.fixed"].classification == "flaky"


def test_skipped_runs_are_excluded_from_pass_rate():
    runs = [
        _report(mixed=PASSED, ghost=SKIPPED),
        _report(mixed=SKIPPED, ghost=SKIPPED),
        _report(mixed=FAILED, ghost=SKIPPED),
        _report(mixed=PASSED),
    ]
    results = _by_id(analyze_reports(runs))

    mixed = results["pkg.mixed"]
    assert (mixed.passed, mixed.failed, mixed.skipped) == (2, 1, 1)
    assert mixed.pass_rate == Fraction(2, 3)
    assert mixed.classification == "flaky"

    ghost = results["pkg.ghost"]
    assert ghost.classification == "skipped"
    assert ghost.pass_rate is None
    assert ghost.history == (SKIPPED, SKIPPED, SKIPPED, None)


def test_duration_p95_nearest_rank():
    runs = [[CaseResult("t", PASSED, float(i))] for i in range(1, 21)]
    (result,) = aggregate_runs(runs)
    assert result.duration_p95 == 19.0
    (single,) = aggregate_runs([[CaseResult("t", PASSED, 3.5)]])
    assert single.duration_p95 == 3.5


def test_duplicate_case_in_run_keeps_failure():
    run = [CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0)]
    (result,) = aggregate_runs([run])
    assert result.history == (FAILED,)
    assert result.classification == "stable_fail"


def test_ranking_by_flakiness_then_failures():
    runs = [
        _report(a_ok=PASSED, b_fail=FAILED, c_fail=FAILED, d_flap=PASSED),
        _report(a_ok=PASSED, b_fail=FAILED, c_fail=PASSED, d_flap=FAILED),
        _report(a_ok=PASSED, b_fail=FAILED, d_flap=PASSED),
    ]
    order = [r.test_id for r in analyze_reports(runs)]
    assert order == ["pkg.d_flap", "pkg.c_fail", "pkg.b_fail", "pkg.a_ok"]


def test_json_and_markdown_are_deterministic():
    runs = [_report(b=PASSED, a=FAILED), _report(a=PASSED, b=FAILED)]
    first = render_json(analyze_reports(runs))
    assert first == render_json(analyze_reports(runs))

    payload = json.loads(first)
    assert list(payload) == sorted(payload)
    assert payload["summary"]["flaky"] == 1
    assert payload["summary"]["newly_regressed"] == 1
    assert [t["test_id"] for t in payload["tests"]] == ["pkg.a", "pkg.b"]
    assert payload["tests"][0]["pass_rate"] == "1/2"

    markdown = render_markdown(analyze_reports(runs))
    lines = markdown.splitlines()
    assert lines[0].startswith("| Rank | Test |")
    assert lines[2] == "| 1 | pkg.a | flaky | 50.00% | 1 | 1 | 0 | 1 | 1.000 |"
    assert markdown == render_markdown(analyze_reports(runs))


def test_markdown_escapes_pipes():
    (result,) = aggregate_runs([[CaseResult("a|b", PASSED, 0.0)]])
    assert "a\\|b" in render_markdown([result])
