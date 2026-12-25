"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_d25o5_031 as jf

BODIES = {"P": "", "F": "<failure/>", "S": "<skipped/>", "R": "<flakyFailure/>"}


def case(code: str, name: str = "t", time: str | None = None) -> str:
    timing = "" if time is None else f' time="{time}"'
    return f'<testcase classname="c" name="{name}"{timing}>{BODIES[code]}</testcase>'


def suite(*cases: str) -> str:
    return "<testsuite>" + "".join(cases) + "</testsuite>"


def report_for(codes: str) -> jf.TriageReport:
    return jf.aggregate_runs([suite(case(code)) for code in codes])


@pytest.mark.parametrize(
    ("codes", "classification", "flakiness", "rate"),
    [
        ("P", jf.STABLE_PASS, Fraction(0), Fraction(1)),
        ("PSP", jf.STABLE_PASS, Fraction(0), Fraction(1)),
        ("F", jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("FSF", jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("PF", jf.NEWLY_REGRESSED, Fraction(0), Fraction(1, 2)),
        ("PPSFF", jf.NEWLY_REGRESSED, Fraction(0), Fraction(1, 2)),
        ("FP", jf.FLAKY, Fraction(1), Fraction(1, 2)),
        ("PFP", jf.FLAKY, Fraction(1), Fraction(2, 3)),
        ("PPFPF", jf.FLAKY, Fraction(3, 4), Fraction(3, 5)),
        ("R", jf.FLAKY, Fraction(1), Fraction(1)),
    ],
)
def test_multi_run_transitions(codes, classification, flakiness, rate):
    (stats,) = report_for(codes).tests
    assert stats.classification == classification
    assert stats.flakiness == flakiness
    assert stats.pass_rate == rate
    assert stats.skipped == codes.count("S")


def test_repeated_entries_in_one_run_are_flaky_and_count_as_failed():
    (stats,) = jf.aggregate_runs([suite(case("F"), case("P"))]).tests
    assert (stats.classification, stats.failed, stats.passed) == (jf.FLAKY, 1, 0)


def test_skipped_only_and_empty_suites():
    report = jf.aggregate_runs(["<testsuites/>", suite(case("S")), suite()])
    assert report.run_count == 3
    assert report.tests == ()
    assert report.skipped_only == (("c", "t"),)
    assert "No executed tests." in jf.render_markdown(report)
    assert "## Skipped only" in jf.render_markdown(report)
    assert json.loads(jf.render_json(report))["tests"] == []


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (20, 19), (21, 20)])
def test_p95_is_nearest_rank(count, expected):
    runs = [suite(case("P", time=str(n))) for n in range(count, 0, -1)]
    assert jf.aggregate_runs(runs).tests[0].duration_p95 == Decimal(expected)


def test_p95_ignores_untimed_and_skipped():
    runs = [suite(case("S", time="9")), suite(case("P"))]
    assert jf.aggregate_runs(runs).tests[0].duration_p95 is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0", "0"),
        (" 1.5 ", "1.5"),
        (".5", "0.5"),
        ("2e1", "20"),
        ("1,234.5", "1234.5"),
        ("0.0000025", "0.000002"),
        ("1e-999999999", "0"),
        ("1000000000", "1000000000"),
    ],
)
def test_valid_times(raw, expected):
    (result,) = jf.parse_junit_xml(suite(case("P", time=raw)))
    assert result.duration == Decimal(expected)


@pytest.mark.parametrize(
    "raw",
    ["", "-1", "nan", "inf", "abc", "1,23", "1000000000.000001", "1e999999999"],
)
def test_invalid_times(raw):
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_xml(suite(case("P", time=raw)))


@pytest.mark.parametrize(
    "prolog",
    [
        '<!DOCTYPE testsuite [<!ENTITY a "aaaa">]>',
        '<?xml version="1.0"?>\n<!-- x --><!DOCTYPE testsuite SYSTEM "file:///x">',
        '\ufeff<!ENTITY a "b">',
    ],
)
def test_entity_payloads_are_rejected(prolog):
    with pytest.raises(jf.JUnitError, match="not allowed"):
        jf.parse_junit_xml(prolog + "<testsuite/>")


@pytest.mark.parametrize("boms", [2, 3])
def test_repeated_bom_cannot_hide_a_doctype(boms):
    document = (
        "\ufeff" * boms
        + '<!DOCTYPE testsuite [<!ENTITY a "x">]>'
        + '<testsuite><testcase name="&a;"/></testsuite>'
    )
    with pytest.raises(jf.JUnitError, match="byte-order mark"):
        jf.parse_junit_xml(document)


def test_single_bom_is_accepted():
    assert jf.parse_junit_xml("\ufeff<testsuite/>") == ()


def test_declaration_text_in_cdata_is_inert():
    body = "<system-out><![CDATA[<!DOCTYPE html>]]></system-out>"
    assert jf.parse_junit_xml(suite(body)) == ()


@pytest.mark.parametrize(
    "document",
    [
        "",
        "  \n",
        "<testsuite>",
        "<!-- open",
        "<html/>",
        "<testsuite>\ud800</testsuite>",
        "<testsuite>&undefined;</testsuite>",
        "<testsuites><testcase name='t'/></testsuites>",
        "<testsuite><testsuites/></testsuite>",
        "<testsuite><testcase/></testsuite>",
        "<testsuite><testcase name=' '/></testsuite>",
    ],
)
def test_malformed_documents(document):
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_xml(document)


def test_format_variants():
    document = (
        '<testsuites xmlns="urn:x"><testsuite><testsuite>'
        '<testcase name="a"><error/></testcase>'
        '<testcase name="b"><rerunError/></testcase>'
        '<testcase name="c" status="notrun"/>'
        '<testcase name="d"><flakyError/></testcase>'
        "</testsuite></testsuite></testsuites>"
    )
    results = jf.parse_junit_xml(document)
    assert [r.outcome for r in results] == ["failed", "failed", "skipped", "passed"]
    assert results[3].retried_failure


@pytest.mark.parametrize("value", [None, b"<testsuite/>", 1])
def test_parse_wrong_type(value):
    with pytest.raises(TypeError):
        jf.parse_junit_xml(value)


@pytest.mark.parametrize("value", [None, "<testsuite/>", {"<testsuite/>"}, [b"x"]])
def test_aggregate_wrong_type(value):
    with pytest.raises(TypeError):
        jf.aggregate_runs(value)


def test_aggregate_empty_and_bad_run():
    with pytest.raises(ValueError):
        jf.aggregate_runs([])
    with pytest.raises(jf.JUnitError, match="run 2"):
        jf.aggregate_runs((suite(), "<bad"))


def test_ranking_and_json_output():
    def run(a: str, b: str, c: str, d: str) -> str:
        return suite(case(a, "pass"), case(b, "fail"), case(c, "mild"), case(d, "wild"))

    runs = [run("P", "F", "P", "P"), run("P", "F", "P", "F"), run("P", "F", "F", "P")]
    runs.append(run("P", "F", "P", "F"))
    report = jf.aggregate_runs(runs)
    output = jf.render_json(report)
    data = json.loads(output)
    assert [t["name"] for t in data["tests"]] == ["wild", "mild", "fail", "pass"]
    assert data["tests"][1] == {
        "rank": 2,
        "classname": "c",
        "name": "mild",
        "classification": "flaky",
        "flakiness": "2/3",
        "failed": 1,
        "passed": 3,
        "skipped": 0,
        "pass_rate": "3/4",
        "duration_p95": None,
    }
    assert output == jf.render_json(jf.aggregate_runs(runs))


def test_markdown_row_and_escaping():
    report = jf.aggregate_runs([suite(case("P", "a|b&#10;c", "1"))])
    row = "| 1 | c | a\\|b\\\\nc | stable_pass | 0/1 | 0 | 1 | 0 | 1/1 | 1.000000 |"
    assert row in jf.render_markdown(report).splitlines()


@pytest.mark.parametrize("renderer", [jf.render_json, jf.render_markdown])
def test_renderers_reject_wrong_type(renderer):
    with pytest.raises(TypeError):
        renderer({})


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"classname": None}, TypeError),
        ({"name": ""}, ValueError),
        ({"outcome": 1}, TypeError),
        ({"outcome": "other"}, ValueError),
        ({"duration": 1.0}, TypeError),
        ({"duration": Decimal("-0.1")}, ValueError),
        ({"duration": Decimal("NaN")}, ValueError),
        ({"retried_failure": 1}, TypeError),
        ({"outcome": "failed", "retried_failure": True}, ValueError),
    ],
)
def test_case_result_validation(changes, error):
    fields = {"classname": "", "name": "t", "outcome": "passed", **changes}
    with pytest.raises(error):
        jf.CaseResult(**fields)


def stats_fields(**changes):
    return {
        "classname": "c",
        "name": "t",
        "classification": jf.FLAKY,
        "passed": 1,
        "failed": 0,
        "skipped": 0,
        "flakiness": Fraction(1),
        "duration_p95": None,
        **changes,
    }


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"name": 1}, TypeError),
        ({"classification": None}, TypeError),
        ({"classification": "x"}, ValueError),
        ({"passed": True}, TypeError),
        ({"failed": -1}, ValueError),
        ({"flakiness": 0.5}, TypeError),
        ({"flakiness": Fraction(-1, 9)}, ValueError),
        ({"flakiness": Fraction(10, 9)}, ValueError),
        ({"duration_p95": 1}, TypeError),
        ({"passed": 0}, ValueError),
        ({"classification": jf.STABLE_FAIL}, ValueError),
        ({"classification": jf.NEWLY_REGRESSED}, ValueError),
    ],
)
def test_stats_validation(changes, error):
    with pytest.raises(error):
        jf.TestStats(**stats_fields(**changes))


def test_report_validation():
    stats = jf.TestStats(**stats_fields())
    assert jf.TriageReport(1, (stats,), ()).run_count == 1
    bad = [
        ((0, (), ()), ValueError),
        (("1", (), ()), TypeError),
        ((1, [], ()), TypeError),
        ((1, (None,), ()), TypeError),
        ((1, (), ("ab",)), TypeError),
        ((1, (), (("c", ""),)), ValueError),
        ((1, (stats,), (("c", "t"),)), ValueError),
        ((1, (jf.TestStats(**stats_fields(skipped=1)),), ()), ValueError),
    ]
    for arguments, error in bad:
        with pytest.raises(error):
            jf.TriageReport(*arguments)
