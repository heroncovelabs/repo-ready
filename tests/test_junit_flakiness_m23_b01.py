"""Tests for the multi-run JUnit flaky-test classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_m23_b01 as jf

BODIES = {
    "P": "",
    "F": "<failure/>",
    "E": "<error/>",
    "S": "<skipped/>",
}


def case(mark="P", name="t", time=None, classname="c"):
    attr = "" if time is None else f' time="{time}"'
    return f'<testcase classname="{classname}" name="{name}"{attr}>{BODIES[mark]}</testcase>'


def suite(*cases):
    return f"<testsuite>{''.join(cases)}</testsuite>"


def only(marks):
    runs = [suite() if m == "-" else suite(case(m)) for m in marks]
    (test,) = jf.analyze_runs(runs).tests
    return test


@pytest.mark.parametrize(
    ("marks", "label", "score", "rate"),
    [
        ("PPP", jf.STABLE_PASS, Fraction(0), Fraction(1)),
        ("P", jf.STABLE_PASS, Fraction(0), Fraction(1)),
        ("FE", jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("F", jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("PF", jf.NEWLY_REGRESSED, Fraction(0), Fraction(1, 2)),
        ("PPFF", jf.NEWLY_REGRESSED, Fraction(0), Fraction(1, 2)),
        ("PSF-", jf.NEWLY_REGRESSED, Fraction(0), Fraction(1, 2)),
        ("FP", jf.FLAKY, Fraction(1, 3), Fraction(1, 2)),
        ("PFP", jf.FLAKY, Fraction(2, 5), Fraction(2, 3)),
        ("FPF", jf.FLAKY, Fraction(2, 5), Fraction(1, 3)),
    ],
)
def test_transitions(marks, label, score, rate):
    test = only(marks)
    assert (test.classification, test.flakiness, test.pass_rate) == (label, score, rate)


@pytest.mark.parametrize("tag", ["flakyFailure", "flakyError"])
def test_surefire_flaky_elements(tag):
    xml = suite(f'<testcase name="t"><{tag}/></testcase>')
    (test,) = jf.analyze_runs([xml]).tests
    assert (test.classification, test.flakiness, test.failures) == (jf.FLAKY, 1, 0)


@pytest.mark.parametrize("tag", ["rerunFailure", "rerunError"])
def test_surefire_rerun_elements_fail(tag):
    xml = suite(f'<testcase name="t"><{tag}/></testcase>')
    assert jf.parse_junit_xml(xml)[0].status == jf.FAILED


def test_duplicate_entries_in_one_run_are_flaky():
    (test,) = jf.analyze_runs([suite(case("F"), case("P"))]).tests
    assert (test.classification, test.failures, test.retried_runs) == (jf.FLAKY, 1, 1)


def test_skipped_only_and_empty_suites():
    report = jf.analyze_runs([suite(case("S")), "<testsuites/>", suite()])
    assert report.tests == ()
    assert report.skipped_only == (("c", "t"),)
    empty = jf.analyze_runs(("<testsuite/>",))
    assert (empty.tests, empty.skipped_only) == ((), ())
    assert json.loads(jf.to_json(empty))["tests"] == []
    assert jf.to_markdown(empty).endswith("| --- |\n")


@pytest.mark.parametrize(("count", "expected"), [(1, "1"), (20, "19"), (21, "20")])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case(time=i)) for i in range(count, 0, -1)]
    assert jf.analyze_runs(runs).tests[0].duration_p95 == Decimal(expected)


def test_p95_ignores_skipped_and_missing_times():
    runs = [suite(case("S", time=9)), suite(case()), suite(case(time="0.10"))]
    assert jf.analyze_runs(runs).tests[0].duration_p95 == Decimal("0.10")
    assert only("P").duration_p95 is None


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("0", "0"),
        (" 1,234.5 ", "1234.5"),
        ("1.5E-3", "0.0015"),
        (".5", "0.5"),
        ("1000000000", "1000000000"),
        ("1e-30", "1e-30"),
        ("0" * 63 + "1", "1"),
    ],
)
def test_supported_times(text, value):
    (result,) = jf.parse_junit_xml(suite(case(time=text)))
    assert result.duration == Decimal(value)


@pytest.mark.parametrize(
    "text",
    ["", "-1", "-0", "nan", "inf", "1,5", "abc", "1000000000.1", "1e-31", "0" * 65,
     "1e9999999999999999999", "1e-9999999999999999999"],
)
def test_bad_times(text):
    with pytest.raises(jf.JUnitFlakinessError):
        jf.parse_junit_xml(suite(case(time=text)))


@pytest.mark.parametrize(
    "xml",
    [
        '<!DOCTYPE testsuite><testsuite/>',
        '<?xml version="1.0"?>\n<!-- x --><!DOCTYPE t [<!ENTITY a "b">]><testsuite/>',
        '\ufeff<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuite/>',
        '<!ENTITY a "b"><testsuite/>',
        '\ufeff\ufeff<!DOCTYPE t [<!ENTITY a "b">]><testsuite/>',
        '\ufeff\ufeff\ufeff<!DOCTYPE t><testsuite/>',
        ' \ufeff<!DOCTYPE t><testsuite/>',
        '<!-- x -->\ufeff<!DOCTYPE t><testsuite/>',
    ],
)
def test_entity_rejection(xml):
    with pytest.raises(jf.UnsafeXMLError):
        jf.analyze_runs([xml])


def test_doctype_text_in_output_is_allowed():
    xml = suite("<system-out><![CDATA[<!DOCTYPE html>]]></system-out>")
    assert jf.parse_junit_xml(xml) == ()


@pytest.mark.parametrize(
    "xml",
    [
        "",
        "  \n",
        "<testsuite>",
        "<!-- open",
        "\ud800<testsuite/>",
        "<html/>",
        "<testsuites><testcase name='t'/></testsuites>",
        "<testsuite><properties><testsuite/></properties></testsuite>",
        "<testsuite><testsuites/></testsuite>",
        "<testsuite><error/></testsuite>",
        "<testsuite><testcase/></testsuite>",
        "<testsuite><testcase name=' '/></testsuite>",
        "<testsuite><testcase name='t'/><testsuite>&a;</testsuite></testsuite>",
    ],
)
def test_invalid_documents(xml):
    with pytest.raises(jf.JUnitFlakinessError):
        jf.parse_junit_xml(xml)


def test_namespaces_and_nesting():
    xml = (
        '<testsuites xmlns="urn:x"><testsuite><testsuite>'
        '<testcase name="t"><failure/></testcase>'
        "</testsuite></testsuite></testsuites>"
    )
    assert jf.parse_junit_xml(xml) == (jf.CaseResult("", "t", jf.FAILED, None),)


@pytest.mark.parametrize("bad", [None, b"<testsuite/>", 1])
def test_parse_type_errors(bad):
    with pytest.raises(TypeError):
        jf.parse_junit_xml(bad)


@pytest.mark.parametrize("bad", [None, "<testsuite/>", [b"<testsuite/>"], [None]])
def test_analyze_type_errors(bad):
    with pytest.raises(TypeError):
        jf.analyze_runs(bad)


def test_no_runs():
    with pytest.raises(jf.JUnitFlakinessError):
        jf.analyze_runs([])


@pytest.mark.parametrize("render", [jf.to_json, jf.to_markdown])
def test_render_type_errors(render):
    with pytest.raises(TypeError):
        render({})


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((1, "t", ("passed",)), TypeError),
        (("c", " ", ("passed",)), jf.JUnitFlakinessError),
        (("c", "t", ["passed"]), TypeError),
        (("c", "t", (1,)), TypeError),
        (("c", "t", ("bad",)), jf.JUnitFlakinessError),
        (("c", "t", ("skipped",)), jf.JUnitFlakinessError),
        (("c", "t", ("passed",), True), TypeError),
        (("c", "t", ("passed",), -1), jf.JUnitFlakinessError),
        (("c", "t", ("passed",), 2), jf.JUnitFlakinessError),
        (("c", "t", ("passed",), 0, 1.0), TypeError),
        (("c", "t", ("passed",), 0, Decimal("-1")), jf.JUnitFlakinessError),
    ],
)
def test_stats_validation(args, error):
    with pytest.raises(error):
        jf.TestStats(*args)


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (("1", ()), TypeError),
        ((0, ()), jf.JUnitFlakinessError),
        ((1, []), TypeError),
        ((1, (), (("c",),)), TypeError),
        ((1, (), (("c", ""),)), jf.JUnitFlakinessError),
        ((2, (jf.TestStats("c", "t", ("passed",)),)), jf.JUnitFlakinessError),
        ((1, (), (("c", "t"), ("c", "t"))), jf.JUnitFlakinessError),
    ],
)
def test_report_validation(args, error):
    with pytest.raises(error):
        jf.FlakinessReport(*args)


def test_ranking_and_exact_output():
    runs = [
        suite(case("P", "a"), case("F", "b"), case("P", "z|_"), case("S", "s")),
        suite(case("P", "a"), case("F", "b"), case("F", "z|_", time="1.50")),
        suite(case("P", "a"), case("F", "b"), case("P", "z|_")),
    ]
    report = jf.analyze_runs(runs)
    assert [t.name for t in report.tests] == ["z|_", "b", "a"]
    data = json.loads(jf.to_json(report))
    assert data["tests"][0] == {
        "rank": 1,
        "classname": "c",
        "name": "z|_",
        "classification": "flaky",
        "flakiness": "2/5",
        "failures": 1,
        "pass_rate": "2/3",
        "duration_p95": "1.50",
        "history": "PFP",
    }
    assert data["skipped_only"] == [{"classname": "c", "name": "s"}]
    markdown = jf.to_markdown(report)
    assert "| 1 | c | z\\|\\_ | flaky | 2/5 | 1 | 2/3 | 1.50 | PFP |\n" in markdown
    assert "| 2 | c | b | stable_fail | 0/1 | 3 | 0/1 | n/a | FFF |\n" in markdown
    assert markdown.endswith("## Skipped only\n\n| Class | Test |\n| --- | --- |\n| c | s |\n")
    assert jf.to_json(jf.analyze_runs(runs)) == jf.to_json(report)
