"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_d25o1_051 as jf

CHILD = {"P": "", "F": "<failure/>", "S": "<skipped/>", "R": "<flakyFailure/>"}


def suite(*cases: str) -> str:
    return f'<testsuite name="s">{"".join(cases)}</testsuite>'


def case(code: str = "P", name: str = "t", time: str | None = None) -> str:
    attr = "" if time is None else f' time="{time}"'
    return f'<testcase classname="c" name="{name}"{attr}>{CHILD[code]}</testcase>'


def runs(history: str) -> list[jf.CIRun]:
    return [jf.CIRun(f"r{i}", (suite(case(c)),)) for i, c in enumerate(history)]


@pytest.mark.parametrize(
    ("history", "label", "rate", "failures", "score"),
    [
        ("P", jf.STABLE_PASS, Fraction(1), 0, Fraction(0)),
        ("F", jf.STABLE_FAIL, Fraction(0), 1, Fraction(0)),
        ("PPF", jf.NEWLY_REGRESSED, Fraction(2, 3), 1, Fraction(0)),
        ("PSFF", jf.NEWLY_REGRESSED, Fraction(1, 3), 2, Fraction(0)),
        ("FP", jf.FLAKY, Fraction(1, 2), 1, Fraction(1)),
        ("PFPP", jf.FLAKY, Fraction(3, 4), 1, Fraction(2, 3)),
        ("R", jf.FLAKY, Fraction(0), 1, Fraction(1)),
        ("PR", jf.FLAKY, Fraction(1, 2), 1, Fraction(1, 2)),
        ("SPS", jf.STABLE_PASS, Fraction(1), 0, Fraction(0)),
    ],
)
def test_transitions(history, label, rate, failures, score):
    (entry,) = jf.aggregate_runs(runs(history)).tests
    assert entry.classification == label
    assert entry.pass_rate == rate
    assert entry.failure_count == failures
    assert entry.flakiness == score


def test_skipped_only_and_empty_suites():
    report = jf.aggregate_runs(runs("SS"))
    assert report.tests == ()
    assert report.skipped_only == (("c", "t"),)
    assert "- c :: t" in jf.to_markdown(report)
    for xml in ("<testsuite/>", "<testsuites/>", "<testsuites><testsuite/></testsuites>"):
        assert jf.parse_junit_xml(xml) == ()
    empty = jf.aggregate_runs((jf.CIRun("a", ("<testsuites/>",)),))
    assert json.loads(jf.to_json(empty))["tests"] == []
    assert jf.to_markdown(empty).count("\n") == 2


def test_merge_within_run_and_across_shards():
    run = jf.CIRun("a", (suite(case("F", time="1")), suite(case("P", time="2"))))
    (entry,) = jf.aggregate_runs([run]).tests
    assert entry.outcomes == (("a", "flaky"),)
    assert entry.duration_p95 == Decimal(2)


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (19, 19), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    history = [
        jf.CIRun(str(i), (suite(case(time=str(i))),)) for i in range(count, 0, -1)
    ]
    assert jf.aggregate_runs(history).tests[0].duration_p95 == Decimal(expected)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0", "0"),
        ("1,234.5", "1234.5"),
        ("1e-3", "0.001"),
        ("0.0000025", "0.000002"),
        ("1e-999999999", "0"),
        ("1000000000", "1000000000"),
    ],
)
def test_valid_times(raw, expected):
    (result,) = jf.parse_junit_xml(suite(case(time=raw)))
    assert result.durations == (Decimal(expected),)


@pytest.mark.parametrize(
    "raw", ["", "-1", "nan", "inf", "1,5", "x", "1000000000.000001", "1e999999999"]
)
def test_invalid_times(raw):
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_xml(suite(case(time=raw)))


@pytest.mark.parametrize(
    "xml",
    [
        '<!DOCTYPE testsuite><testsuite/>',
        '<?xml version="1.0"?><!-- x --><!DOCTYPE a [<!ENTITY e "v">]><testsuite/>',
        '\ufeff<!DOCTYPE a SYSTEM "file:///etc/passwd"><testsuite/>',
        '<!ENTITY e "v"><testsuite/>',
    ],
)
def test_entity_rejection(xml):
    with pytest.raises(jf.UnsafeXMLError):
        jf.parse_junit_xml(xml)
    with pytest.raises(jf.UnsafeXMLError):
        jf.aggregate_runs([jf.CIRun("a", (xml,))])


def test_declaration_text_in_output_is_allowed():
    xml = suite(
        '<!-- <!DOCTYPE x> --><testcase name="t">'
        "<system-out><![CDATA[<!DOCTYPE html>]]></system-out></testcase>"
    )
    (result,) = jf.parse_junit_xml(xml)
    assert (result.classname, result.outcome) == ("s", jf.PASSED)


@pytest.mark.parametrize(
    "xml",
    [
        "",
        "  ",
        "<testsuite>",
        "<html/>",
        "<testsuites><testcase name='t'/></testsuites>",
        "<testsuite><testcase/></testsuite>",
        "<testsuite><testcase name=' '/></testsuite>",
        "<testsuite name='\ud800'/>",
    ],
)
def test_malformed_reports(xml):
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_xml(xml)


def test_dialects_and_namespaces():
    xml = (
        '<a:testsuites xmlns:a="u"><a:testsuite><a:testsuite name="in">'
        '<a:testcase name="e"><a:error/></a:testcase>'
        '<a:testcase name="n" status="notrun" time="1"/>'
        "</a:testsuite></a:testsuite></a:testsuites>"
    )
    assert jf.parse_junit_xml(xml) == (
        jf.CaseResult("in", "e", jf.FAILED),
        jf.CaseResult("in", "n", jf.SKIPPED),
    )


def test_ranked_deterministic_output():
    history = []
    for i, codes in enumerate(("PPF", "FPF", "PFF")):
        xml = suite(*(case(code, name) for code, name in zip(codes, "abz")))
        history.append(jf.CIRun(f"r{i}", (xml,)))
    # a: P F P, b: P P F, z: F F F
    report = jf.aggregate_runs(history)
    assert [e.name for e in report.tests] == ["a", "z", "b"]
    text = jf.to_json(report)
    assert text == jf.to_json(jf.aggregate_runs(history))
    first = json.loads(text)["tests"][0]
    assert first["pass_rate"] == "2/3"
    assert first["flakiness"] == "1/1"
    assert first["duration_p95"] is None
    assert "| 1 | c | a | flaky | 1/1 | 1 | 2/3 | - |" in jf.to_markdown(report)


def test_markdown_escaping():
    xml = suite('<testcase name="a|b&#10;&lt;i&gt;"/>')
    text = jf.to_markdown(jf.aggregate_runs([jf.CIRun("a", (xml,))]))
    assert "a\\|b &lt;i&gt;" in text


@pytest.mark.parametrize("function", [jf.parse_junit_xml, jf.to_json, jf.to_markdown])
@pytest.mark.parametrize("value", [None, b"<testsuite/>", 1])
def test_wrong_argument_types(function, value):
    with pytest.raises(TypeError):
        function(value)


@pytest.mark.parametrize(
    ("value", "error"),
    [(None, TypeError), ("x", TypeError), ([1], TypeError), ([], ValueError)],
)
def test_bad_runs(value, error):
    with pytest.raises(error):
        jf.aggregate_runs(value)


def test_duplicate_run_id():
    with pytest.raises(ValueError):
        jf.aggregate_runs(runs("P") * 2)


ENTRY = jf.TriageEntry("c", "t", (("a", "passed"),))


@pytest.mark.parametrize(
    ("factory", "error"),
    [
        (lambda: jf.CIRun(1, ("x",)), TypeError),
        (lambda: jf.CIRun(" ", ("x",)), ValueError),
        (lambda: jf.CIRun("a", ["x"]), TypeError),
        (lambda: jf.CIRun("a", ()), ValueError),
        (lambda: jf.CIRun("a", ("",)), ValueError),
        (lambda: jf.CaseResult("c", "", "passed"), ValueError),
        (lambda: jf.CaseResult("c", "t", "odd"), ValueError),
        (lambda: jf.CaseResult("c", "t", "passed", (1.0,)), TypeError),
        (lambda: jf.CaseResult("c", "t", "passed", (Decimal(-1),)), ValueError),
        (lambda: jf.TriageEntry("c", "t", ()), ValueError),
        (lambda: jf.TriageEntry("c", "t", (("a", "skipped"),)), ValueError),
        (lambda: jf.TriageEntry("c", "t", (("a",),)), ValueError),
        (lambda: jf.TriageEntry("c", "t", [("a", "passed")]), TypeError),
        (lambda: jf.TriageEntry("c", "t", ENTRY.outcomes * 2), ValueError),
        (lambda: jf.TriageEntry("c", "t", ENTRY.outcomes, 1), TypeError),
        (lambda: jf.TriageReport((), ()), ValueError),
        (lambda: jf.TriageReport(("b",), (ENTRY,)), ValueError),
        (lambda: jf.TriageReport(("a",), (None,)), TypeError),
        (lambda: jf.TriageReport(("a",), (ENTRY,), (("c", "t"),)), ValueError),
        (lambda: jf.TriageReport(("a",), (), (("c",),)), ValueError),
    ],
)
def test_record_validation(factory, error):
    with pytest.raises(error):
        factory()
