import json
from fractions import Fraction

import pytest

from repo_ready.junit_flakiness_d25o6b_067 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    UnsafeJUnitXMLError,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def _ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{time}"/>'


def _fail(name: str, time: str = "1.0") -> str:
    return (
        f'<testcase classname="pkg.T" name="{name}" time="{time}">'
        '<failure message="boom"/></testcase>'
    )


def _skip(name: str) -> str:
    return f'<testcase classname="pkg.T" name="{name}"><skipped/></testcase>'


def _by_id(report):
    return {test.test_id: test for test in report.tests}


def test_parse_outcomes_and_durations():
    xml = _report(
        _ok("a", "0.5"),
        _fail("b"),
        '<testcase name="c"><error/></testcase>',
        _skip("d"),
    )
    assert parse_junit_xml(xml) == (
        CaseResult("pkg.T.a", PASSED, 0.5),
        CaseResult("pkg.T.b", FAILED, 1.0),
        CaseResult("c", FAILED, 0.0),
        CaseResult("pkg.T.d", SKIPPED, 0.0),
    )


def test_parse_bare_testsuite_and_bytes():
    xml = b'<?xml version="1.0"?><testsuite><testcase name="x"/></testsuite>'
    assert parse_junit_xml(xml) == (CaseResult("x", PASSED, 0.0),)


@pytest.mark.parametrize(
    "xml",
    [
        '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
        "<testsuites><testcase name='&x;'/></testsuites>",
        "<!doctype testsuites><testsuites/>",
        '<testsuites><!ENTITY x "y"></testsuites>',
    ],
)
def test_rejects_doctype_and_entity_payloads(xml):
    with pytest.raises(UnsafeJUnitXMLError):
        parse_junit_xml(xml)
    with pytest.raises(UnsafeJUnitXMLError):
        analyze_junit_runs([_report(_ok("a")), xml])


@pytest.mark.parametrize(
    "xml",
    ["<testsuites>", "<html/>", "<testsuite><testcase/></testsuite>",
     '<testsuite><testcase name="a" time="fast"/></testsuite>'],
)
def test_rejects_malformed_documents(xml):
    with pytest.raises(ValueError):
        parse_junit_xml(xml)


def test_multi_run_transitions():
    runs = [
        _report(_ok("stable"), _fail("broken"), _ok("flip"), _ok("regress")),
        _report(_ok("stable"), _fail("broken"), _fail("flip"), _ok("regress")),
        _report(_ok("stable"), _fail("broken"), _ok("flip"), _fail("regress")),
        _report(_ok("stable"), _fail("broken"), _fail("flip"), _fail("regress")),
    ]
    tests = _by_id(analyze_junit_runs(runs))

    assert tests["pkg.T.stable"].classification == "stable_pass"
    assert tests["pkg.T.stable"].pass_rate == Fraction(1)
    assert tests["pkg.T.broken"].classification == "stable_fail"
    assert tests["pkg.T.broken"].pass_rate == Fraction(0)
    assert tests["pkg.T.flip"].classification == "flaky"
    assert tests["pkg.T.flip"].flips == 3
    assert tests["pkg.T.flip"].pass_rate == Fraction(1, 2)
    assert tests["pkg.T.regress"].classification == "newly_regressed"
    assert tests["pkg.T.regress"].flips == 1


def test_fail_then_pass_is_flaky():
    runs = [_report(_fail("t")), _report(_ok("t"))]
    assert analyze_junit_runs(runs).tests[0].classification == "flaky"


def test_skipped_and_missing_runs_are_ignored_for_classification():
    runs = [
        _report(_ok("t"), _skip("never")),
        _report(_skip("t"), _skip("never")),
        _report(_fail("t")),
    ]
    tests = _by_id(analyze_junit_runs(runs))

    t = tests["pkg.T.t"]
    assert t.classification == "newly_regressed"
    assert (t.passed, t.failed, t.skipped) == (1, 1, 1)
    assert t.pass_rate == Fraction(1, 2)
    assert t.history == (PASSED, SKIPPED, FAILED)

    never = tests["pkg.T.never"]
    assert never.classification == "skipped"
    assert never.pass_rate is None
    assert never.duration_p95 is None
    assert never.history == (SKIPPED, SKIPPED, None)


def test_duplicate_cases_in_one_run_take_worst_outcome():
    report = analyze_junit_runs([_report(_ok("t", "1"), _fail("t", "3"))])
    assert report.tests[0].classification == "stable_fail"
    assert report.tests[0].duration_p95 == 3.0


def test_duration_p95_nearest_rank():
    runs = [[CaseResult("t", PASSED, float(i))] for i in range(1, 21)]
    runs.append([CaseResult("t", SKIPPED, 99.0)])
    assert classify_runs(runs).tests[0].duration_p95 == 19.0


def test_empty_suites():
    report = analyze_junit_runs(["<testsuites/>", '<testsuite tests="0"></testsuite>'])
    assert report.run_count == 2
    assert report.tests == ()
    payload = json.loads(render_json(report))
    assert payload["tests"] == []
    assert payload["summary"]["flaky"] == 0
    assert "_No test cases found._" in render_markdown(report)
    assert classify_runs([]).tests == ()


def test_ranking_and_deterministic_rendering():
    runs = [
        _report(_fail("b"), _ok("flip"), _fail("a"), _ok("ok"), _ok("reg")),
        _report(_fail("b"), _fail("flip"), _fail("a"), _ok("ok"), _fail("reg")),
        _report(_fail("b"), _ok("flip"), _ok("ok"), _fail("reg")),
    ]
    report = analyze_junit_runs(runs)
    assert [t.test_id for t in report.tests] == [
        "pkg.T.flip", "pkg.T.reg", "pkg.T.b", "pkg.T.a", "pkg.T.ok",
    ]

    rendered = render_json(report)
    assert rendered == render_json(analyze_junit_runs(runs))
    payload = json.loads(rendered)
    assert list(payload) == sorted(payload)
    assert payload["summary"] == {
        "flaky": 1, "newly_regressed": 1, "skipped": 0,
        "stable_fail": 2, "stable_pass": 1,
    }
    assert payload["tests"][0]["pass_rate"] == "2/3"

    markdown = render_markdown(report)
    assert markdown.startswith("# Flaky test triage (3 runs)\n")
    assert "| 1 | pkg.T.flip | flaky | 2/3 | 2 | 1 | 0 | 2 | 1.000 |" in markdown
    assert markdown.splitlines()[-1].startswith("| 5 | pkg.T.ok | stable_pass | 1 ")


def test_markdown_escapes_pipes_in_test_ids():
    report = classify_runs([[CaseResult("a|b", PASSED, 0.25)]])
    assert "| a\\|b |" in render_markdown(report)
