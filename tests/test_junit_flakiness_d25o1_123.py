"""Tests for the multi-run JUnit flakiness triage module."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_d25o1_123 as jf


def suite(*cases: str) -> str:
    return f"<testsuite>{''.join(cases)}</testsuite>"


def case(name: str = "t", body: str = "", attrs: str = "") -> str:
    return f'<testcase name="{name}" {attrs}>{body}</testcase>'


BODIES = {"P": "", "F": "<failure/>", "S": "<skipped/>"}


def history(pattern: str) -> jf.TriageReport:
    return jf.analyze_junit_runs([suite(case(body=BODIES[c])) for c in pattern])


@pytest.mark.parametrize(
    ("pattern", "classification", "score", "rate"),
    [
        ("P", jf.STABLE_PASS, Fraction(0), Fraction(1)),
        ("PSP", jf.STABLE_PASS, Fraction(0), Fraction(1)),
        ("FF", jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("PF", jf.NEWLY_REGRESSED, Fraction(0), Fraction(1, 2)),
        ("PPSFF", jf.NEWLY_REGRESSED, Fraction(0), Fraction(1, 2)),
        ("FP", jf.FLAKY, Fraction(1), Fraction(1, 2)),
        ("PFP", jf.FLAKY, Fraction(1), Fraction(2, 3)),
        ("PPFPF", jf.FLAKY, Fraction(3, 4), Fraction(3, 5)),
    ],
)
def test_transitions(pattern, classification, score, rate):
    (test,) = history(pattern).tests
    assert test.classification == classification
    assert test.flakiness == score
    assert test.pass_rate == rate
    assert test.skipped == pattern.count("S")


@pytest.mark.parametrize("tag", ["flakyFailure", "flakyError"])
def test_retry_pass_is_flaky(tag):
    (test,) = jf.analyze_junit_runs([suite(case(body=f"<{tag}/>"))]).tests
    assert (test.classification, test.flakiness, test.failed) == (jf.FLAKY, 1, 0)


@pytest.mark.parametrize("tag", ["failure", "error", "rerunFailure", "rerunError"])
def test_failure_elements(tag):
    (result,) = jf.parse_junit_run(suite(case(body=f"<{tag}/>")))
    assert result.outcome == jf.FAILED


@pytest.mark.parametrize(
    "attrs", ['status="notrun"', 'result="skipped"', 'result="suppressed"']
)
def test_skip_attributes(attrs):
    (result,) = jf.parse_junit_run(suite(case(attrs=attrs)))
    assert result.outcome == jf.SKIPPED


def test_duplicates_in_a_run_are_merged():
    xml = suite(
        case(attrs='time="1"'), case(body="<failure/>", attrs='time="0.5"')
    )
    (test,) = jf.analyze_junit_runs([xml]).tests
    assert (test.classification, test.failed, test.passed) == (jf.FLAKY, 1, 0)
    assert test.duration_p95 == Decimal("1.5")


def test_skipped_only_and_empty_suites():
    report = jf.analyze_junit_runs(
        ["<testsuite/>", "<testsuites/>", suite(case(body="<skipped/>"))]
    )
    assert report.run_count == 3
    assert report.tests == ()
    assert report.skipped_only == ("t",)
    markdown = jf.report_to_markdown(report)
    assert "No executed tests." in markdown
    assert "## Never executed\n\n- t\n" in markdown


def test_nested_namespaced_suites_keep_order_and_ids():
    xml = (
        '\ufeff<?xml version="1.0" encoding="UTF-8"?>'
        '<testsuites xmlns="urn:x"><testsuite><testsuite>'
        '<testcase classname=" C " name=" a "/></testsuite>'
        '<testcase name="b"/></testsuite></testsuites>'
    )
    assert [r.test_id for r in jf.parse_junit_run(xml)] == ["C.a", "b"]


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case(attrs=f'time="{n}"')) for n in range(count, 0, -1)]
    assert jf.analyze_junit_runs(runs).tests[0].duration_p95 == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0", Decimal(0)),
        ("0e9999", Decimal(0)),
        ("1,234.5", Decimal("1234.5")),
        ("1.0E-4", Decimal("0.0001")),
        ("1000000000", jf.MAX_DURATION_SECONDS),
        ("1e-30", Decimal("1e-30")),
        ("", None),
    ],
)
def test_accepted_times(raw, expected):
    (result,) = jf.parse_junit_run(suite(case(attrs=f'time="{raw}"')))
    assert result.duration == expected


@pytest.mark.parametrize(
    "raw", ["-1", "nan", "inf", "x", "1,2", "1000000000.1", "1e-31", "1e99999"]
)
def test_rejected_times(raw):
    with pytest.raises(ValueError):
        jf.parse_junit_run(suite(case(attrs=f'time="{raw}"')))


@pytest.mark.parametrize(
    "payload",
    [
        '<!DOCTYPE testsuite [<!ENTITY a "b">]><testsuite>&a;</testsuite>',
        '<?xml version="1.0"?><!-- c --><!DOCTYPE testsuite><testsuite/>',
        '<testsuite><!ENTITY a "b"></testsuite>',
    ],
)
def test_declarations_rejected(payload):
    with pytest.raises(ValueError, match="DOCTYPE and ENTITY"):
        jf.parse_junit_run(payload)


def test_declaration_text_in_comment_or_cdata_is_harmless():
    body = "<system-out><![CDATA[<!DOCTYPE html>]]></system-out><!-- <!ENTITY -->"
    assert len(jf.parse_junit_run(suite(case(body=body)))) == 1


@pytest.mark.parametrize(
    "xml",
    [
        "",
        "  \n",
        "<testsuite>",
        "<html/>",
        "<testsuite><testcase/></testsuite>",
        suite(case(name=" ")),
        f"<testsuites>{case()}</testsuites>",
        f"<testsuite><properties>{case()}</properties></testsuite>",
        suite(case(body=case())),
        "<testsuite>\ud800</testsuite>",
    ],
)
def test_invalid_documents(xml):
    with pytest.raises(ValueError):
        jf.parse_junit_run(xml)


@pytest.mark.parametrize(
    ("function", "argument", "error"),
    [
        (jf.parse_junit_run, b"<testsuite/>", TypeError),
        (jf.analyze_junit_runs, "<testsuite/>", TypeError),
        (jf.analyze_junit_runs, [None], TypeError),
        (jf.analyze_junit_runs, [], ValueError),
        (jf.aggregate_runs, None, TypeError),
        (jf.aggregate_runs, [None], TypeError),
        (jf.aggregate_runs, [["x"]], TypeError),
        (jf.aggregate_runs, [], ValueError),
        (jf.report_to_json, None, TypeError),
        (jf.report_to_markdown, {}, TypeError),
    ],
)
def test_argument_errors(function, argument, error):
    with pytest.raises(error):
        function(argument)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"test_id": 1}, TypeError),
        ({"test_id": " "}, ValueError),
        ({"test_id": "\ud800"}, ValueError),
        ({"outcome": 1}, TypeError),
        ({"outcome": "ok"}, ValueError),
        ({"duration": 1.0}, TypeError),
        ({"duration": Decimal("-1")}, ValueError),
        ({"duration": Decimal("NaN")}, ValueError),
        ({"retried": 1}, TypeError),
        ({"outcome": jf.FAILED, "retried": True}, ValueError),
    ],
)
def test_case_result_validation(kwargs, error):
    with pytest.raises(error):
        jf.CaseResult(**{"test_id": "t", "outcome": jf.PASSED, **kwargs})


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"classification": 1}, TypeError),
        ({"classification": "odd"}, ValueError),
        ({"passed": True}, TypeError),
        ({"skipped": -1}, ValueError),
        ({"passed": 0}, ValueError),
        ({"flakiness": 0.5}, TypeError),
        ({"flakiness": Fraction(2)}, ValueError),
        ({"flakiness": Fraction(1)}, ValueError),
    ],
)
def test_triage_validation(kwargs, error):
    valid = {
        "test_id": "t",
        "classification": jf.STABLE_PASS,
        "passed": 1,
        "failed": 0,
        "skipped": 0,
        "flakiness": Fraction(0),
        "duration_p95": None,
    }
    with pytest.raises(error):
        jf.TestTriage(**{**valid, **kwargs})


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((0, (), ()), ValueError),
        (("1", (), ()), TypeError),
        ((1, [], ()), TypeError),
        ((1, (), []), TypeError),
        ((1, (), ("b", "a")), ValueError),
        ((1, (), ("a", "a")), ValueError),
    ],
)
def test_report_validation(args, error):
    with pytest.raises(error):
        jf.TriageReport(*args)


def test_ranking_and_rendering_are_deterministic():
    first = suite(
        case("z_pass", attrs='time="0.250"'),
        case("flip"),
        case("b|fail", "<failure/>"),
        case("a_fail", "<failure/>"),
    )
    second = suite(
        case("a_fail", "<failure/>"),
        case("b|fail", "<failure/>"),
        case("flip", "<failure/>"),
        case("flip2"),
        case("z_pass"),
    )
    third = suite(case("flip"))
    report = jf.analyze_junit_runs([first, second, third])
    assert [t.test_id for t in report.tests] == [
        "flip",
        "a_fail",
        "b|fail",
        "flip2",
        "z_pass",
    ]

    rendered = jf.report_to_json(report)
    assert rendered == jf.report_to_json(jf.analyze_junit_runs([first, second, third]))
    data = json.loads(rendered)
    assert data["summary"] == {
        "flaky": 1,
        "newly_regressed": 0,
        "stable_fail": 2,
        "stable_pass": 2,
        "skipped_only": 0,
    }
    assert data["tests"][0]["pass_rate"] == "2/3"
    assert data["tests"][0]["flakiness"] == "1/1"
    assert data["tests"][4]["duration_p95"] == "0.25"

    markdown = jf.report_to_markdown(report)
    assert "| 1 | flip | flaky | 1/1 | 1 | 2 | 0 | 2/3 | n/a |" in markdown
    assert r"| 3 | b\|fail | stable\_fail | 0/1 | 2 | 0 | 0 | 0/1 | n/a |" in markdown
