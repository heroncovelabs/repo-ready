"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_m23_d01 as mod

BODIES = {
    "P": "",
    "F": "<failure/>",
    "E": "<error/>",
    "S": "<skipped/>",
    "R": "<flakyFailure/>",
}


def case(code: str, name: str = "t", time: str | None = None) -> str:
    attr = "" if time is None else f' time="{time}"'
    return f'<testcase classname="C" name="{name}"{attr}>{BODIES[code]}</testcase>'


def suite(*cases: str) -> str:
    return f"<testsuite>{''.join(cases)}</testsuite>"


def history(codes: str) -> mod.TestTriage:
    return mod.classify_runs([suite(case(code)) for code in codes]).tests[0]


@pytest.mark.parametrize(
    ("codes", "expected", "flakiness", "rate"),
    [
        ("P", mod.STABLE_PASS, Fraction(0), Fraction(1)),
        ("F", mod.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("FE", mod.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("PF", mod.NEWLY_REGRESSED, Fraction(0), Fraction(1, 2)),
        ("PPFF", mod.NEWLY_REGRESSED, Fraction(0), Fraction(1, 2)),
        ("PSF", mod.NEWLY_REGRESSED, Fraction(0), Fraction(1, 2)),
        ("FP", mod.FLAKY, Fraction(1), Fraction(1, 2)),
        ("PFP", mod.FLAKY, Fraction(1), Fraction(2, 3)),
        ("PPFPP", mod.FLAKY, Fraction(1, 2), Fraction(4, 5)),
        ("R", mod.FLAKY, Fraction(1), Fraction(1)),
        ("SPS", mod.STABLE_PASS, Fraction(0), Fraction(1)),
    ],
)
def test_transitions(codes, expected, flakiness, rate):
    result = history(codes)
    assert result.classification == expected
    assert result.flakiness == flakiness
    assert result.pass_rate == rate


def test_skipped_only_and_absent_runs():
    report = mod.classify_runs(
        [suite(case("S", "s"), case("P")), suite(case("S", "s"))]
    )
    assert report.skipped_only == (("C", "s"),)
    assert (report.tests[0].passed, report.tests[0].skipped) == (1, 0)


def test_duplicates_in_one_run_are_flaky():
    result = mod.classify_runs([suite(case("P"), case("F"))]).tests[0]
    assert (result.classification, result.passed, result.failed) == (mod.FLAKY, 0, 1)


@pytest.mark.parametrize(("count", "expected"), [(1, 1.0), (20, 19.0), (21, 20.0)])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case("P", time=str(i))) for i in range(count, 0, -1)]
    assert mod.classify_runs(runs).tests[0].duration_p95 == expected


def test_p95_ignores_skipped_and_untimed():
    runs = [suite(case("S", time="9")), suite(case("P"))]
    assert mod.classify_runs(runs).tests[0].duration_p95 is None


@pytest.mark.parametrize(
    ("raw", "seconds"),
    [("0", 0.0), (".5", 0.5), ("1e2", 100.0), ("1,234.5", 1234.5), (" 2 ", 2.0)],
)
def test_time_formats(raw, seconds):
    assert mod.parse_junit_xml(suite(case("P", time=raw)))[0].duration == seconds


@pytest.mark.parametrize("raw", ["", "-1", "nan", "inf", "1e999", "1,23", "x"])
def test_bad_time(raw):
    with pytest.raises(ValueError, match="time"):
        mod.parse_junit_xml(suite(case("P", time=raw)))


@pytest.mark.parametrize(
    "xml", ["<testsuite/>", "<testsuites/>", "<testsuites><testsuite/></testsuites>"]
)
def test_empty_suites(xml):
    report = mod.classify_runs([xml])
    assert report.tests == () and report.skipped_only == ()
    assert json.loads(mod.render_json(report))["tests"] == []
    assert mod.render_markdown(report).endswith("---: |\n")


def test_namespace_nesting_and_bom():
    xml = (
        '\ufeff<a:testsuites xmlns:a="u"><a:testsuite><a:testsuite>'
        '<a:testcase name="n"><a:error/></a:testcase>'
        "</a:testsuite></a:testsuite></a:testsuites>"
    )
    assert mod.parse_junit_xml(xml) == (mod.CaseResult("", "n", mod.FAILED),)


@pytest.mark.parametrize(
    "xml",
    [
        '<!DOCTYPE testsuite [<!ENTITY a "b">]><testsuite>&a;</testsuite>',
        '<?xml version="1.0"?><!-- c -->\n<!DOCTYPE testsuite><testsuite/>',
        '<!ENTITY a "b"><testsuite/>',
    ],
)
def test_declarations_rejected(xml):
    with pytest.raises(ValueError, match="DOCTYPE and ENTITY"):
        mod.parse_junit_xml(xml)


def test_declaration_text_in_comment_and_cdata_allowed():
    xml = (
        "<!-- <!DOCTYPE x> --><testsuite><system-out>"
        "<![CDATA[<!DOCTYPE html>]]></system-out></testsuite>"
    )
    assert mod.parse_junit_xml(xml) == ()


@pytest.mark.parametrize(
    "xml",
    [
        "",
        "  \n",
        "<testsuite>",
        "<!-- open",
        "<html/>",
        "<testsuite><testcase/></testsuite>",
        '<testsuite><testcase name=" "/></testsuite>',
        '<testsuite name="\ud800"/>',
    ],
)
def test_malformed_xml(xml):
    with pytest.raises(ValueError):
        mod.parse_junit_xml(xml)


@pytest.mark.parametrize("value", [None, b"<testsuite/>", 1])
def test_parse_type_errors(value):
    with pytest.raises(TypeError):
        mod.parse_junit_xml(value)


@pytest.mark.parametrize("runs", [None, "<testsuite/>", b"x", {"a"}, [1]])
def test_runs_type_errors(runs):
    with pytest.raises(TypeError):
        mod.classify_runs(runs)


def test_runs_value_errors():
    with pytest.raises(ValueError, match="at least one"):
        mod.classify_runs([])
    with pytest.raises(ValueError, match="run 1"):
        mod.classify_runs(["<testsuite/>", ""])


@pytest.mark.parametrize("render", [mod.render_json, mod.render_markdown])
def test_render_type_error(render):
    with pytest.raises(TypeError):
        render({})


def test_ranking_and_output():
    codes = {"z_stable": "PPP", "b_fail": "FFF", "reg": "PFF", "flaky": "PFP"}
    runs = [
        suite(*(case(seq[i], name, "1.5") for name, seq in codes.items()))
        for i in range(3)
    ]
    report = mod.classify_runs(runs)
    assert [t.name for t in report.tests] == ["flaky", "b_fail", "reg", "z_stable"]
    data = json.loads(mod.render_json(report))
    assert data["tests"][0] == {
        "rank": 1,
        "classname": "C",
        "name": "flaky",
        "classification": "flaky",
        "passed": 2,
        "failed": 1,
        "skipped": 0,
        "pass_rate": "2/3",
        "flakiness": "1",
        "duration_p95": 1.5,
    }
    markdown = mod.render_markdown(report)
    assert "| 1 | C.flaky | flaky | 1 | 1 | 2/3 | 1.5 |" in markdown
    assert mod.render_json(mod.classify_runs(runs)) == mod.render_json(report)


def test_markdown_escaping_and_skipped_section():
    report = mod.classify_runs([suite(case("S", "a|b&#10;c"))])
    assert "## Skipped in every run\n\n- C.a\\|b c\n" in mod.render_markdown(report)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"classname": 1}, TypeError),
        ({"name": ""}, ValueError),
        ({"status": 1}, TypeError),
        ({"status": "x"}, ValueError),
        ({"retried": 1}, TypeError),
        ({"status": "failed", "retried": True}, ValueError),
        ({"duration": 1}, TypeError),
        ({"duration": -0.1}, ValueError),
        ({"duration": float("inf")}, ValueError),
    ],
)
def test_case_result_validation(kwargs, error):
    values = {"classname": "", "name": "n", "status": "passed", **kwargs}
    with pytest.raises(error):
        mod.CaseResult(**values)


def triage(**kwargs) -> mod.TestTriage:
    values = {
        "classname": "",
        "name": "n",
        "classification": mod.STABLE_PASS,
        "passed": 1,
        "failed": 0,
        "skipped": 0,
        "flakiness": Fraction(0),
        "duration_p95": None,
    }
    return mod.TestTriage(**{**values, **kwargs})


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"passed": True}, TypeError),
        ({"failed": -1}, ValueError),
        ({"classification": None}, TypeError),
        ({"classification": "x"}, ValueError),
        ({"flakiness": 0}, TypeError),
        ({"duration_p95": "1"}, TypeError),
        ({"passed": 0}, ValueError),
        ({"classification": mod.FLAKY}, ValueError),
        ({"classification": mod.FLAKY, "flakiness": Fraction(2)}, ValueError),
        ({"flakiness": Fraction(1)}, ValueError),
        ({"failed": 1}, ValueError),
        ({"classification": mod.STABLE_FAIL}, ValueError),
        ({"classification": mod.NEWLY_REGRESSED}, ValueError),
    ],
)
def test_triage_validation(kwargs, error):
    with pytest.raises(error):
        triage(**kwargs)


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (("1", ()), TypeError),
        ((0, ()), ValueError),
        ((1, []), TypeError),
        ((1, (1,)), TypeError),
        ((1, (), ("ab",)), TypeError),
        ((1, (), (("", ""),)), ValueError),
        ((1, (triage(skipped=1),)), ValueError),
        ((1, (triage(),), (("", "n"),)), ValueError),
    ],
)
def test_report_validation(args, error):
    with pytest.raises(error):
        mod.FlakinessReport(*args)


def test_report_limits_accepted():
    assert mod.FlakinessReport(1, (triage(),)).run_count == 1
