import json
from fractions import Fraction

import pytest

from repo_ready.junit_flakiness_d24e1_313 import (
    FAILED,
    FLAKY,
    MISSING,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_junit_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str]) -> str:
    """Build a JUnit report from ``{name: "pass"|"fail"|"error"|"skip"}``."""
    children = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error/>",
        "skip": "<skipped/>",
    }
    body = "".join(
        f'<testcase classname="pkg" name="{name}" time="1.5">{children[kind]}</testcase>'
        for name, kind in cases.items()
    )
    return f'<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _by_id(report):
    return {t.identifier: t for t in report.tests}


def test_parse_statuses_and_durations():
    xml = (
        '<?xml version="1.0"?><testsuite name="s">'
        '<testcase classname="a" name="ok" time="0.25"/>'
        '<testcase classname="a" name="bad"><failure/></testcase>'
        '<testcase name="err"><error/></testcase>'
        '<testcase classname="a" name="skip"><skipped/></testcase>'
        "</testsuite>"
    )
    cases = parse_junit_xml(xml)
    assert [(c.identifier, c.status, c.duration) for c in cases] == [
        ("a.ok", PASSED, 0.25),
        ("a.bad", FAILED, 0.0),
        ("err", FAILED, 0.0),
        ("a.skip", SKIPPED, 0.0),
    ]


@pytest.mark.parametrize(
    "xml", ["<testsuites/>", '<testsuite name="empty" tests="0"></testsuite>']
)
def test_empty_suites_parse_to_no_cases(xml):
    assert parse_junit_xml(xml) == ()


def test_empty_runs_produce_empty_report():
    report = analyze_junit_runs(["<testsuites/>", "<testsuites/>"])
    assert report.run_count == 2
    assert report.tests == ()
    payload = json.loads(render_json(report))
    assert payload["tests"] == []
    assert payload["summary"] == {
        FLAKY: 0,
        NEWLY_REGRESSED: 0,
        STABLE_FAIL: 0,
        STABLE_PASS: 0,
    }
    assert "_no executed tests_" in render_markdown(report)


@pytest.mark.parametrize(
    "xml",
    [
        '<!DOCTYPE x [<!ENTITY a "b">]><testsuites>&a;</testsuites>',
        '<?xml version="1.0"?>\n<!doctype testsuites SYSTEM "file:///etc/passwd">'
        "<testsuites/>",
        '<testsuites><!-- <!ENTITY x "y"> --></testsuites>',
        "<!DOCTYPE lol [<!ENTITY lol 'lol'><!ENTITY lol2 '&lol;&lol;'>]>"
        "<testsuites>&lol2;</testsuites>",
    ],
)
def test_doctype_and_entity_payloads_are_rejected(xml):
    with pytest.raises(ValueError, match="DOCTYPE or ENTITY"):
        parse_junit_xml(xml)


def test_entity_rejection_fails_whole_analysis():
    with pytest.raises(ValueError):
        analyze_junit_runs(["<testsuites/>", '<!DOCTYPE x [<!ENTITY a "b">]><testsuites/>'])


@pytest.mark.parametrize(
    "xml",
    [
        "",
        "   ",
        "<testsuites>",
        "<report/>",
        '<testsuite><testcase name="t" time="-1"/></testsuite>',
        '<testsuite><testcase name="t" time="nan"/></testsuite>',
        '<testsuite><testcase name="t" time="1,5"/></testsuite>',
    ],
)
def test_invalid_reports_are_rejected(xml):
    with pytest.raises(ValueError):
        parse_junit_xml(xml)


def test_non_string_input_rejected():
    with pytest.raises(TypeError):
        parse_junit_xml(b"<testsuites/>")


def test_multi_run_transitions_classify_each_test():
    runs = [
        _report({"stable": "pass", "broken": "fail", "flaky": "pass", "regress": "pass", "fixed": "fail"}),
        _report({"stable": "pass", "broken": "error", "flaky": "fail", "regress": "pass", "fixed": "pass"}),
        _report({"stable": "pass", "broken": "fail", "flaky": "pass", "regress": "fail", "fixed": "pass"}),
        _report({"stable": "pass", "broken": "fail", "flaky": "fail", "regress": "fail", "fixed": "pass"}),
    ]
    tests = _by_id(analyze_junit_runs(runs))

    assert tests["pkg.stable"].classification == STABLE_PASS
    assert tests["pkg.broken"].classification == STABLE_FAIL
    assert tests["pkg.flaky"].classification == FLAKY
    assert tests["pkg.flaky"].flips == 3
    assert tests["pkg.regress"].classification == NEWLY_REGRESSED
    assert tests["pkg.regress"].flips == 1
    # Recovering from failure is a mix of outcomes, not a regression.
    assert tests["pkg.fixed"].classification == FLAKY

    assert tests["pkg.stable"].pass_rate == Fraction(1)
    assert tests["pkg.broken"].pass_rate == Fraction(0)
    assert tests["pkg.flaky"].pass_rate == Fraction(1, 2)
    assert tests["pkg.fixed"].pass_rate == Fraction(3, 4)


def test_single_failure_in_latest_run_is_newly_regressed():
    runs = [_report({"t": "pass"}), _report({"t": "pass"}), _report({"t": "fail"})]
    test = analyze_junit_runs(runs).tests[0]
    assert test.classification == NEWLY_REGRESSED
    assert test.pass_rate == Fraction(2, 3)


def test_skipped_and_missing_runs_are_excluded_from_rates():
    runs = [
        _report({"t": "pass", "always_skipped": "skip"}),
        _report({"t": "skip", "always_skipped": "skip"}),
        _report({}),
        _report({"t": "fail", "always_skipped": "skip"}),
    ]
    report = analyze_junit_runs(runs)
    assert report.skipped_only == ("pkg.always_skipped",)
    (test,) = report.tests
    assert test.history == (PASSED, SKIPPED, MISSING, FAILED)
    assert test.skipped == 1
    assert test.pass_rate == Fraction(1, 2)
    assert test.classification == NEWLY_REGRESSED

    markdown = render_markdown(report)
    assert "`PS-F`" in markdown
    assert "Skipped in every run:\n\n- pkg.always_skipped" in markdown


def test_skip_between_identical_outcomes_is_not_a_flip():
    runs = [_report({"t": "fail"}), _report({"t": "skip"}), _report({"t": "fail"})]
    test = analyze_junit_runs(runs).tests[0]
    assert test.classification == STABLE_FAIL
    assert test.flips == 0


def test_duplicate_cases_in_one_run_take_worst_status():
    xml = (
        '<testsuites><testsuite><testcase name="t" time="1"/></testsuite>'
        '<testsuite><testcase name="t" time="2"><failure/></testcase></testsuite>'
        "</testsuites>"
    )
    test = analyze_junit_runs([xml]).tests[0]
    assert test.history == (FAILED,)
    assert test.duration_p95 == 3.0


def test_duration_p95_uses_nearest_rank():
    runs = [
        f'<testsuite><testcase name="t" time="{seconds}"/></testsuite>'
        for seconds in range(1, 21)
    ]
    runs.append('<testsuite><testcase name="t" time="99"><skipped/></testcase></testsuite>')
    test = analyze_junit_runs(runs).tests[0]
    # ceil(0.95 * 20) = 19th smallest; the skipped run's time is ignored.
    assert test.duration_p95 == 19.0
    single = analyze_junit_runs(['<testsuite><testcase name="t" time="4.5"/></testsuite>'])
    assert single.tests[0].duration_p95 == 4.5


def test_ranking_by_flips_then_failures_then_identifier():
    runs = [
        _report({"b_fail": "fail", "a_fail": "fail", "pass": "pass", "flaky": "pass", "reg": "pass"}),
        _report({"b_fail": "fail", "a_fail": "fail", "pass": "pass", "flaky": "fail", "reg": "fail"}),
        _report({"b_fail": "fail", "a_fail": "fail", "pass": "pass", "flaky": "pass", "reg": "fail"}),
    ]
    report = analyze_junit_runs(runs)
    assert [t.identifier for t in report.tests] == [
        "pkg.flaky",
        "pkg.reg",
        "pkg.a_fail",
        "pkg.b_fail",
        "pkg.pass",
    ]


def test_json_output_is_deterministic_and_sorted():
    runs = [_report({"z": "pass", "a": "pass"}), _report({"a": "fail", "z": "pass"})]
    reversed_order = [_report({"a": "pass", "z": "pass"}), _report({"z": "pass", "a": "fail"})]
    output = render_json(analyze_junit_runs(runs))
    assert output == render_json(analyze_junit_runs(reversed_order))

    payload = json.loads(output)
    assert list(payload) == sorted(payload)
    assert payload["run_count"] == 2
    assert payload["summary"][NEWLY_REGRESSED] == 1
    assert payload["summary"][STABLE_PASS] == 1
    first = payload["tests"][0]
    assert list(first) == sorted(first)
    assert first == {
        "classification": NEWLY_REGRESSED,
        "duration_p95": 1.5,
        "failed": 1,
        "flips": 1,
        "history": [PASSED, FAILED],
        "identifier": "pkg.a",
        "pass_rate": "1/2",
        "passed": 1,
        "rank": 1,
        "skipped": 0,
    }


def test_markdown_table_rows_and_escaping():
    xml_one = '<testsuite><testcase name="a|b" time="0.5"/></testsuite>'
    xml_two = '<testsuite><testcase name="a|b" time="0.5"><failure/></testcase></testsuite>'
    markdown = render_markdown(analyze_junit_runs([xml_one, xml_two]))
    lines = markdown.splitlines()
    assert lines[0] == "# Flaky test triage (2 runs)"
    assert lines[2].startswith("| Rank | Test | Classification |")
    assert lines[4] == (
        "| 1 | a\\|b | newly_regressed | 1/2 (50.0%) | 1 | 1 | 0.500 | `PF` |"
    )
