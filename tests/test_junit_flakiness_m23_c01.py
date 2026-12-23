"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_m23_c01 as jf


def suite(*cases: str) -> str:
    return f"<testsuite>{''.join(cases)}</testsuite>"


def case(body: str = "", name: str = "t", extra: str = "") -> str:
    return f'<testcase classname="c" name="{name}" {extra}>{body}</testcase>'


P = suite(case())
F = suite(case("<failure/>"))
S = suite(case("<skipped/>"))


def only(*runs: str) -> jf.CaseStats:
    (stats,) = jf.analyze_runs(list(runs)).tests
    return stats


@pytest.mark.parametrize(
    ("runs", "label", "flakiness", "rate"),
    [
        ((P, P), jf.STABLE_PASS, Fraction(0), Fraction(1)),
        ((F, F), jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ((P, F), jf.NEWLY_REGRESSED, Fraction(0), Fraction(1, 2)),
        ((P, P, F, S, F), jf.NEWLY_REGRESSED, Fraction(0), Fraction(1, 2)),
        ((F, P), jf.FLAKY, Fraction(1), Fraction(1, 2)),
        ((P, F, P), jf.FLAKY, Fraction(1), Fraction(2, 3)),
        ((P, P, F, P), jf.FLAKY, Fraction(2, 3), Fraction(3, 4)),
    ],
)
def test_transitions(runs, label, flakiness, rate):
    stats = only(*runs)
    assert (stats.classification, stats.flakiness, stats.pass_rate) == (
        label,
        flakiness,
        rate,
    )


@pytest.mark.parametrize(
    "document",
    [
        suite(case("<flakyFailure/>")),
        suite(case("<flakyError/>")),
        suite(case(), case("<error/>")),
        suite(case("<failure/>"), case()),
    ],
)
def test_retries_within_one_run_are_flaky(document):
    assert only(document).classification == jf.FLAKY


def test_rerun_failures_add_failed_attempts():
    stats = only(suite(case("<failure/><rerunFailure/><rerunError/>")))
    assert (stats.classification, stats.failed) == (jf.STABLE_FAIL, 3)


@pytest.mark.parametrize(
    "body",
    [
        "<rerunFailure/>",
        "<flakyFailure/><failure/>",
        "<flakyError/><skipped/>",
    ],
)
def test_contradictory_outcomes_rejected(body):
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_xml(suite(case(body)))


def test_skipped_tests():
    report = jf.analyze_runs(
        [S, suite(case(extra='status="notrun"'), case(name="d", extra='status="disabled"'))]
    )
    assert report.tests == ()
    assert report.skipped_only == (("c", "d"), ("c", "t"))
    assert only(S, P).skipped == 1
    assert "| c | t |" in jf.render_markdown(jf.analyze_runs([S]))


@pytest.mark.parametrize(
    "document",
    [
        "<testsuite/>",
        "<testsuites/>",
        "<testsuites><testsuite/></testsuites>",
        "\ufeff<?xml version='1.0' encoding='UTF-8'?><testsuite/>",
    ],
)
def test_empty_suites(document):
    report = jf.analyze_runs([document])
    assert (report.tests, report.skipped_only) == ((), ())
    assert json.loads(jf.render_json(report))["tests"] == []
    assert len(jf.render_markdown(report).splitlines()) == 2


def test_nested_namespaced_suites_keep_order():
    document = (
        '<testsuites xmlns="urn:x"><testsuite><properties/><testsuite>'
        '<testcase name="b"/></testsuite><testcase name="a"/></testsuite></testsuites>'
    )
    assert [c.name for c in jf.parse_junit_xml(document)] == ["b", "a"]


@pytest.mark.parametrize(
    "document",
    [
        '<!DOCTYPE testsuite><testsuite/>',
        '<!DOCTYPE t [<!ENTITY a "b">]><testsuite>&a;</testsuite>',
        '<?xml version="1.0"?><!-- x --><!DOCTYPE t SYSTEM "file:///x"><testsuite/>',
        '<testsuite><!ENTITY a "b"></testsuite>',
    ],
)
def test_entity_payloads_rejected(document):
    with pytest.raises(jf.JUnitError, match="DOCTYPE"):
        jf.parse_junit_xml(document)


def test_declaration_text_in_cdata_and_comments_is_allowed():
    body = "<system-out><![CDATA[<!DOCTYPE html>]]></system-out><!-- <!ENTITY -->"
    assert len(jf.parse_junit_xml(suite(case(body)))) == 1


@pytest.mark.parametrize(
    "document",
    [
        "",
        "  \n",
        "<testsuite>",
        "<html/>",
        "<testsuite>\ud800</testsuite>",
        "<testsuites><testcase name='a'/></testsuites>",
        "<testsuite><wrap><testcase name='a'/></wrap></testsuite>",
        "<testsuite><testcase name='a'><testcase name='b'/></testcase></testsuite>",
        "<testsuite><testsuites/></testsuite>",
        "<testsuite><testcase/></testsuite>",
        "<testsuite><testcase name=' '/></testsuite>",
    ],
)
def test_malformed_documents(document):
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_xml(document)


def test_size_limit():
    document = "<testsuite/>" + " " * (jf.MAX_XML_CHARS - 12)
    assert jf.parse_junit_xml(document) == ()
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_xml(document + " ")


@pytest.mark.parametrize("value", ["0", "1.5", ".5", "2e3", "1000000000", "0." + "1" * 30])
def test_valid_times(value):
    document = suite(case(extra=f'time="{value}"'))
    assert jf.parse_junit_xml(document)[0].duration == Decimal(value)


@pytest.mark.parametrize(
    "value",
    ["", "-1", "NaN", "inf", "1,5", "abc", "1000000000.1", "0." + "1" * 31],
)
def test_invalid_times(value):
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_xml(suite(case(extra=f'time="{value}"')))


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case(extra=f'time="{i}"')) for i in range(count, 0, -1)]
    assert only(*runs).duration_p95 == Decimal(expected)


def test_p95_missing():
    assert only(P).duration_p95 is None


@pytest.mark.parametrize("value", [None, b"<testsuite/>", 1])
def test_wrong_types(value):
    with pytest.raises(TypeError):
        jf.parse_junit_xml(value)
    with pytest.raises(TypeError):
        jf.analyze_runs(value)
    with pytest.raises(TypeError):
        jf.analyze_runs([value])
    with pytest.raises(TypeError):
        jf.render_json(value)
    with pytest.raises(TypeError):
        jf.render_markdown(value)


def test_run_limits_and_run_number():
    with pytest.raises(TypeError):
        jf.analyze_runs(P)
    with pytest.raises(jf.JUnitError):
        jf.analyze_runs([])
    assert jf.analyze_runs([P] * jf.MAX_RUNS).run_count == jf.MAX_RUNS
    with pytest.raises(jf.JUnitError):
        jf.analyze_runs([P] * (jf.MAX_RUNS + 1))
    with pytest.raises(jf.JUnitError, match="run 2"):
        jf.analyze_runs([P, ""])


def test_ranking_and_output():
    first = suite(case(name="ok"), case("<failure/>", "bad"), case(name="x|y"))
    second = suite(
        case(name="ok"), case("<failure/>", "bad"), case("<failure/>", "x|y")
    )
    third = suite(case("<failure/>", "bad"), case(name="x|y"))
    report = jf.analyze_runs([first, second, third])
    data = json.loads(jf.render_json(report))
    assert [t["name"] for t in data["tests"]] == ["x|y", "bad", "ok"]
    assert data["tests"][0] == {
        "classification": "flaky",
        "classname": "c",
        "duration_p95": None,
        "failed": 1,
        "flakiness": "1/1",
        "name": "x|y",
        "pass_rate": "2/3",
        "passed": 2,
        "skipped": 0,
    }
    markdown = jf.render_markdown(report)
    assert "| 1 | c | x\\|y | flaky | 1/1 | 1 | 2 | 0 | 2/3 | - |" in markdown
    assert jf.render_json(report) == jf.render_json(
        jf.analyze_runs([first, second, third])
    )


def test_markdown_escapes_control_characters():
    report = jf.analyze_runs([suite(case(name="a&#10;b"))])
    assert "a\\\\u000ab" in jf.render_markdown(report)


def stats_fields(**changes):
    fields = {
        "classname": "",
        "name": "t",
        "classification": jf.STABLE_PASS,
        "passed": 1,
        "failed": 0,
        "skipped": 0,
        "flakiness": Fraction(0),
        "duration_p95": None,
    }
    return {**fields, **changes}


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"classname": None}, TypeError),
        ({"name": ""}, jf.JUnitError),
        ({"classification": 1}, TypeError),
        ({"classification": "other"}, jf.JUnitError),
        ({"passed": True}, TypeError),
        ({"skipped": -1}, jf.JUnitError),
        ({"passed": 0}, jf.JUnitError),
        ({"failed": 1}, jf.JUnitError),
        ({"flakiness": 0}, TypeError),
        ({"flakiness": Fraction(1)}, jf.JUnitError),
        ({"classification": jf.FLAKY, "failed": 1}, jf.JUnitError),
        (
            {"classification": jf.FLAKY, "failed": 1, "flakiness": Fraction(2)},
            jf.JUnitError,
        ),
        ({"duration_p95": 1.0}, TypeError),
        ({"duration_p95": Decimal("-1")}, jf.JUnitError),
        ({"duration_p95": Decimal("NaN")}, jf.JUnitError),
    ],
)
def test_case_stats_validation(changes, error):
    with pytest.raises(error):
        jf.CaseStats(**stats_fields(**changes))


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        (("1", (), ()), TypeError),
        ((0, (), ()), jf.JUnitError),
        ((jf.MAX_RUNS + 1, (), ()), jf.JUnitError),
        ((1, [], ()), TypeError),
        ((1, (), (("a",),)), TypeError),
        ((1, (), (("a", ""),)), jf.JUnitError),
        ((1, (), (("a", "b"), ("a", "b"))), jf.JUnitError),
    ],
)
def test_report_validation(arguments, error):
    with pytest.raises(error):
        jf.FlakinessReport(*arguments)
