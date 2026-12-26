import json
from fractions import Fraction

import pytest

from repo_ready.junit_flakiness_d26o8b_094 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitParseError,
    analyze_reports,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str], times: dict[str, str] | None = None) -> str:
    times = times or {}
    body = []
    for name, outcome in cases.items():
        time = times.get(name, "0.1")
        inner = {
            PASSED: "",
            FAILED: '<failure message="boom"/>',
            SKIPPED: "<skipped/>",
            "error": '<error message="crash"/>',
        }[outcome]
        body.append(
            f'<testcase classname="pkg.Suite" name="{name}" time="{time}">'
            f"{inner}</testcase>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'
    )


def _by_id(report):
    return {stats.test_id: stats for stats in report.tests}


def test_parse_outcomes_and_durations():
    results = parse_junit_xml(
        _report(
            {"ok": PASSED, "bad": FAILED, "skip": SKIPPED, "err": "error"},
            {"ok": "1.5"},
        )
    )
    assert results == [
        CaseResult("pkg.Suite.ok", PASSED, 1.5),
        CaseResult("pkg.Suite.bad", FAILED, 0.1),
        CaseResult("pkg.Suite.skip", SKIPPED, 0.1),
        CaseResult("pkg.Suite.err", FAILED, 0.1),
    ]


def test_parse_single_testsuite_root_and_bytes():
    xml = b'<testsuite name="s"><testcase name="t"/></testsuite>'
    assert parse_junit_xml(xml) == [CaseResult("t", PASSED, 0.0)]


@pytest.mark.parametrize(
    "xml",
    [
        "<testsuites/>",
        '<testsuites><testsuite name="empty" tests="0"/></testsuites>',
    ],
)
def test_empty_suites(xml):
    assert parse_junit_xml(xml) == []
    report = analyze_reports([xml, xml])
    assert report.tests == ()
    assert report.skipped_only == ()
    assert json.loads(render_json(report)) == {
        "run_count": 2,
        "skipped_only": [],
        "tests": [],
    }
    assert "_no executed tests_" in render_markdown(report)


@pytest.mark.parametrize(
    "xml",
    [
        '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
        "<testsuites><testsuite name='&lol;'/></testsuites>",
        '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
        "<testsuites><!ENTITY x 'y'></testsuites>",
        b"<!doctype testsuites><testsuites/>",
    ],
)
def test_rejects_doctype_and_entity_payloads(xml):
    with pytest.raises(JUnitParseError, match="DOCTYPE/ENTITY"):
        parse_junit_xml(xml)


def test_rejects_non_utf8_bytes():
    xml = '<testsuites/>'.encode("utf-16")
    with pytest.raises(JUnitParseError, match="UTF-8"):
        parse_junit_xml(xml)


@pytest.mark.parametrize(
    "xml",
    [
        "<testsuites>",
        "<html/>",
        "<testsuites><testcase classname='a'/></testsuites>",
        "<testsuites><testcase name='t' time='fast'/></testsuites>",
        "<testsuites><testcase name='t' time='-1'/></testsuites>",
    ],
)
def test_rejects_malformed_reports(xml):
    with pytest.raises(JUnitParseError):
        parse_junit_xml(xml)


def test_multi_run_transitions():
    runs = [
        {"stable": PASSED, "broken": FAILED, "flaky": PASSED, "regress": PASSED, "fixed": FAILED},
        {"stable": PASSED, "broken": FAILED, "flaky": FAILED, "regress": PASSED, "fixed": PASSED},
        {"stable": PASSED, "broken": FAILED, "flaky": PASSED, "regress": FAILED, "fixed": PASSED},
        {"stable": PASSED, "broken": FAILED, "flaky": FAILED, "regress": FAILED, "fixed": PASSED},
    ]
    report = analyze_reports([_report(run) for run in runs])
    stats = _by_id(report)

    assert stats["pkg.Suite.stable"].classification == STABLE_PASS
    assert stats["pkg.Suite.broken"].classification == STABLE_FAIL
    assert stats["pkg.Suite.flaky"].classification == FLAKY
    assert stats["pkg.Suite.regress"].classification == NEWLY_REGRESSED
    assert stats["pkg.Suite.fixed"].classification == FLAKY

    assert stats["pkg.Suite.flaky"].pass_rate == Fraction(1, 2)
    assert stats["pkg.Suite.flaky"].flip_rate == Fraction(1)
    assert stats["pkg.Suite.regress"].flip_rate == Fraction(1, 3)
    assert stats["pkg.Suite.fixed"].pass_rate == Fraction(3, 4)
    assert stats["pkg.Suite.broken"].pass_rate == Fraction(0)

    # Ranked by flip rate, then failure count, then id.
    assert [s.test_id for s in report.tests] == [
        "pkg.Suite.flaky",
        "pkg.Suite.regress",
        "pkg.Suite.fixed",
        "pkg.Suite.broken",
        "pkg.Suite.stable",
    ]


def test_regression_after_single_pass_is_newly_regressed():
    report = analyze_reports(
        [_report({"t": PASSED}), _report({"t": FAILED}), _report({"t": FAILED})]
    )
    assert report.tests[0].classification == NEWLY_REGRESSED
    assert report.tests[0].history == (PASSED, FAILED, FAILED)


def test_skipped_runs_are_excluded_from_rates():
    runs = [
        _report({"t": PASSED, "never": SKIPPED}),
        _report({"t": SKIPPED, "never": SKIPPED}, {"t": "99"}),
        _report({"t": PASSED}),
    ]
    report = analyze_reports(runs)
    (stats,) = report.tests
    assert stats.classification == STABLE_PASS
    assert stats.skips == 1
    assert stats.pass_rate == Fraction(1)
    assert stats.history == (PASSED, PASSED)
    assert stats.duration_p95 == 0.1
    assert report.skipped_only == ("pkg.Suite.never",)
    assert "`pkg.Suite.never`" in render_markdown(report)


def test_tests_missing_from_some_runs_use_present_runs_only():
    report = analyze_reports([_report({"a": PASSED}), _report({"b": FAILED})])
    stats = _by_id(report)
    assert stats["pkg.Suite.a"].classification == STABLE_PASS
    assert stats["pkg.Suite.b"].classification == STABLE_FAIL
    assert report.run_count == 2


def test_duplicate_case_in_run_keeps_worst_outcome():
    run = [
        CaseResult("t", PASSED, 1.0),
        CaseResult("t", FAILED, 2.0),
        CaseResult("t", SKIPPED, 3.0),
    ]
    (stats,) = classify_runs([run]).tests
    assert stats.history == (FAILED,)
    assert stats.duration_p95 == 2.0


def test_duration_p95_nearest_rank():
    runs = [[CaseResult("t", PASSED, float(i))] for i in range(1, 21)]
    (stats,) = classify_runs(runs).tests
    assert stats.duration_p95 == 19.0
    (single,) = classify_runs([[CaseResult("t", PASSED, 4.2)]]).tests
    assert single.duration_p95 == 4.2


def test_json_output_is_deterministic_and_sorted():
    runs = [_report({"b": PASSED, "a": FAILED}), _report({"a": PASSED, "b": PASSED})]
    first = render_json(analyze_reports(runs))
    second = render_json(analyze_reports(list(runs)))
    assert first == second
    payload = json.loads(first)
    assert list(payload) == sorted(payload)
    assert payload["tests"][0] == {
        "classification": FLAKY,
        "duration_p95": 0.1,
        "failures": 1,
        "flip_rate": 1.0,
        "flip_rate_exact": "1",
        "history": [FAILED, PASSED],
        "pass_rate": 0.5,
        "pass_rate_exact": "1/2",
        "passes": 1,
        "skips": 0,
        "test_id": "pkg.Suite.a",
    }
    assert payload["tests"][1]["test_id"] == "pkg.Suite.b"


def test_markdown_table_ranks_and_escapes():
    runs = [
        [CaseResult("x|y", PASSED, 0.5), CaseResult("z", FAILED, 1.0)],
        [CaseResult("x|y", FAILED, 0.25), CaseResult("z", FAILED, 1.0)],
    ]
    markdown = render_markdown(classify_runs(runs))
    lines = markdown.splitlines()
    assert lines[0] == "# Flaky test triage (2 runs)"
    assert lines[4] == (
        "| 1 | `x\\|y` | newly_regressed | 50.00% (1/2) | 1 | 1.00 | 0.500 |"
    )
    assert lines[5] == "| 2 | `z` | stable_fail | 0.00% (0/2) | 2 | 0.00 | 1.000 |"
