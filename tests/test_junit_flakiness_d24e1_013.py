"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_d24e1_013 as jf

PASS = ""
FAIL = "<failure/>"
SKIP = "<skipped/>"


def case(body: str = PASS, name: str = "t", attrs: str = "") -> str:
    return f'<testcase classname="c" name="{name}" {attrs}>{body}</testcase>'


def suite(*cases: str) -> str:
    return f"<testsuite>{''.join(cases)}</testsuite>"


def only(*bodies: str) -> jf.TestSummary:
    return jf.analyze_runs([suite(case(body)) for body in bodies]).tests[0]


@pytest.mark.parametrize(
    ("bodies", "expected", "flakiness"),
    [
        ((PASS, PASS), "stable_pass", 0),
        ((FAIL, "<error/>"), "stable_fail", 0),
        ((FAIL,), "stable_fail", 0),
        ((PASS, FAIL), "newly_regressed", 0),
        ((PASS, SKIP, FAIL, FAIL), "newly_regressed", 0),
        ((FAIL, PASS), "flaky", 1),
        ((PASS, FAIL, PASS), "flaky", 2),
        (("<flakyFailure/>",), "flaky", 1),
        ((PASS, "<flakyError/>"), "flaky", 2),
    ],
)
def test_transitions(bodies, expected, flakiness):
    test = only(*bodies)
    assert (test.classification, test.flakiness) == (expected, flakiness)


def test_exact_pass_rate_and_skipped_runs():
    test = only(PASS, FAIL, SKIP, PASS)
    assert test.pass_rate == Fraction(2, 3)
    assert (test.passes, test.failures, test.skipped_runs) == (2, 1, 1)


def test_reruns_count_as_attempts():
    test = only("<failure/><rerunFailure/><rerunError/>")
    assert (test.failures, test.classification) == (3, "stable_fail")
    assert only("<rerunFailure/>").failures == 1


def test_duplicate_entries_in_one_run_are_flaky():
    report = jf.analyze_runs([suite(case(PASS), case(FAIL))])
    assert report.tests[0].classification == "flaky"


@pytest.mark.parametrize(
    "attrs", ['status="notrun"', 'result="skipped"', 'result="suppressed"']
)
def test_skip_attributes(attrs):
    assert jf.parse_junit_xml(suite(case(attrs=attrs)))[0].attempts == ()


def test_skipped_only_and_absent_tests():
    report = jf.analyze_runs(
        [suite(case(SKIP, "s")), suite(case(SKIP, "s"), case(PASS, "new"))]
    )
    assert report.skipped_only == (("c", "s"),)
    assert [t.name for t in report.tests] == ["new"]
    assert "- c :: s\n" in jf.render_markdown(report)
    assert json.loads(jf.render_json(report))["skipped_only"] == [
        {"classname": "c", "name": "s"}
    ]


@pytest.mark.parametrize(
    "xml",
    ["<testsuite/>", "<testsuites/>", "<testsuites><testsuite/></testsuites>"],
)
def test_empty_suites(xml):
    report = jf.analyze_runs([xml])
    assert report.tests == () and report.skipped_only == ()
    assert jf.render_markdown(report).count("\n") == 2
    assert json.loads(jf.render_json(report))["tests"] == []


@pytest.mark.parametrize(("count", "expected"), [(1, "1"), (20, "19"), (21, "20")])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case(attrs=f'time="{i}"')) for i in range(count, 0, -1)]
    assert jf.analyze_runs(runs).tests[0].duration_p95 == Decimal(expected)


def test_p95_ignores_skips_and_missing_times():
    runs = [suite(case(SKIP, attrs='time="9"')), suite(case())]
    assert jf.analyze_runs(runs).tests[0].duration_p95 is None


@pytest.mark.parametrize(
    ("time", "expected"),
    [
        ("0", "0"),
        ("0.500", "0.5"),
        (".25", "0.25"),
        ("1,234.5", "1234.5"),
        ("1E-3", "0.001"),
        ("1000000000", "1000000000"),
        ("1." + "0" * 30, "1"),
    ],
)
def test_valid_times(time, expected):
    report = jf.analyze_runs([suite(case(attrs=f'time="{time}"'))])
    assert json.loads(jf.render_json(report))["tests"][0]["duration_p95"] == expected


@pytest.mark.parametrize(
    "time",
    ["", " ", "-1", "NaN", "inf", "abc", "1,23", "1000000000.1", "1." + "0" * 31],
)
def test_invalid_times(time):
    with pytest.raises(ValueError):
        jf.parse_junit_xml(suite(case(attrs=f'time="{time}"')))


@pytest.mark.parametrize(
    "xml",
    [
        '<!DOCTYPE testsuite><testsuite/>',
        '<!DOCTYPE t [<!ENTITY a "b">]><testsuite>&a;</testsuite>',
        '<?xml version="1.0"?><!-- x --><!DOCTYPE t SYSTEM "f"><testsuite/>',
        '<testsuite><!ENTITY a "b"></testsuite>',
        "<testsuite><!-- open</testsuite>",
        "<testsuite><?open</testsuite>",
    ],
)
def test_declarations_rejected(xml):
    with pytest.raises(ValueError, match="DOCTYPE"):
        jf.parse_junit_xml(xml)


def test_declaration_text_in_cdata_and_comments_is_allowed():
    body = "<system-out><![CDATA[<!DOCTYPE html>]]></system-out><!-- <!ENTITY -->"
    xml = '\ufeff<?xml version="1.0"?>' + suite(case(body))
    assert jf.parse_junit_xml(xml)[0].attempts == (True,)


@pytest.mark.parametrize(
    "xml",
    [
        "",
        "  \n",
        "<testsuite>",
        "<html/>",
        "<testsuite>\ud800</testsuite>",
        "<testsuite><testcase/></testsuite>",
        suite(case(name=" ")),
    ],
)
def test_malformed_documents(xml):
    with pytest.raises(ValueError):
        jf.parse_junit_xml(xml)


def test_length_limit():
    base = "<testsuite/>"
    padded = base + " " * (jf.MAX_XML_CHARS - len(base))
    assert jf.parse_junit_xml(padded) == ()
    with pytest.raises(ValueError, match="too long"):
        jf.parse_junit_xml(padded + " ")


def test_run_limits():
    assert jf.analyze_runs(("<testsuite/>",) * jf.MAX_RUNS).run_count == jf.MAX_RUNS
    for runs in ([], ["<testsuite/>"] * (jf.MAX_RUNS + 1)):
        with pytest.raises(ValueError):
            jf.analyze_runs(runs)


@pytest.mark.parametrize(
    ("function", "argument"),
    [
        (jf.parse_junit_xml, b"<testsuite/>"),
        (jf.parse_junit_xml, None),
        (jf.analyze_runs, "<testsuite/>"),
        (jf.analyze_runs, {"<testsuite/>"}),
        (jf.analyze_runs, [None]),
        (jf.render_json, {}),
        (jf.render_markdown, None),
    ],
)
def test_wrong_types(function, argument):
    with pytest.raises(TypeError):
        function(argument)


SUMMARY = {
    "classname": "",
    "name": "t",
    "classification": "flaky",
    "passes": 1,
    "failures": 1,
    "skipped_runs": 0,
    "flakiness": 1,
    "duration_p95": None,
}


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"classname": None}, TypeError),
        ({"name": ""}, ValueError),
        ({"classification": 1}, TypeError),
        ({"classification": "other"}, ValueError),
        ({"passes": True}, TypeError),
        ({"failures": -1}, ValueError),
        ({"passes": 0, "failures": 0}, ValueError),
        ({"duration_p95": 1.0}, TypeError),
        ({"duration_p95": Decimal("NaN")}, ValueError),
        ({"duration_p95": Decimal(-1)}, ValueError),
    ],
)
def test_summary_validation(changes, error):
    with pytest.raises(error):
        jf.TestSummary(**{**SUMMARY, **changes})


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((0, (), ()), ValueError),
        ((jf.MAX_RUNS + 1, (), ()), ValueError),
        (("1", (), ()), TypeError),
        ((1, [], ()), TypeError),
        ((1, (), (("a",),)), TypeError),
        ((1, (), (("a", ""),)), ValueError),
    ],
)
def test_report_validation(args, error):
    with pytest.raises(error):
        jf.TriageReport(*args)


def test_case_result_validation():
    with pytest.raises(TypeError):
        jf.TestCaseResult("c", "t", [True], None)
    with pytest.raises(ValueError):
        jf.TestCaseResult("c", "", (), None)


def test_ranking_and_exact_output():
    runs = [
        suite(case(PASS, "a"), case(FAIL, "b"), case(PASS, "f|x")),
        suite(case(PASS, "a"), case(FAIL, "b"), case(FAIL, "f|x")),
        suite(case(PASS, "a"), case(FAIL, "b"), case(PASS, "f|x")),
    ]
    report = jf.analyze_runs(runs)
    assert [t.name for t in report.tests] == ["f|x", "b", "a"]
    rows = jf.render_markdown(report).splitlines()
    assert rows[2] == "| 1 | c | f\\|x | flaky | 2 | 1 | 2/3 | - | 0 |"
    assert rows[4] == "| 3 | c | a | stable_pass | 0 | 0 | 1/1 | - | 0 |"
    first = json.loads(jf.render_json(report))["tests"][0]
    assert first["rank"] == 1 and first["pass_rate"] == "2/3"
    assert jf.render_json(report) == jf.render_json(jf.analyze_runs(runs))


def test_markdown_neutralizes_newlines():
    report = jf.analyze_runs([suite(case(name="a&#10;b"))])
    assert "| a b |" in jf.render_markdown(report)
