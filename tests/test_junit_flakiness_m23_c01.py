"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_m23_c01 as jf

CHILD = {"P": "", "F": "<failure/>", "E": "<error/>", "S": "<skipped/>"}


def suite(*cases: str) -> str:
    return f'<testsuite name="s">{"".join(cases)}</testsuite>'


def case(code: str = "P", name: str = "t", time: str | None = None) -> str:
    attr = "" if time is None else f' time="{time}"'
    return f'<testcase classname="c" name="{name}"{attr}>{CHILD[code]}</testcase>'


def history(codes: str) -> jf.TestReport:
    return jf.aggregate_runs([suite(case(code)) for code in codes]).tests[0]


@pytest.mark.parametrize(
    ("codes", "label", "rate", "flakiness", "failures"),
    [
        ("P", jf.STABLE_PASS, Fraction(1), Fraction(0), 0),
        ("FE", jf.STABLE_FAIL, Fraction(0), Fraction(0), 2),
        ("PPF", jf.NEWLY_REGRESSED, Fraction(2, 3), Fraction(0), 1),
        ("PSFF", jf.NEWLY_REGRESSED, Fraction(1, 3), Fraction(0), 2),
        ("FP", jf.FLAKY, Fraction(1, 2), Fraction(1), 1),
        ("PFP", jf.FLAKY, Fraction(2, 3), Fraction(1), 1),
        ("PPFFP", jf.FLAKY, Fraction(3, 5), Fraction(1, 2), 2),
        ("SPS", jf.STABLE_PASS, Fraction(1), Fraction(0), 0),
    ],
)
def test_transitions(codes, label, rate, flakiness, failures):
    test = history(codes)
    assert test.classification == label
    assert test.pass_rate == rate
    assert test.flakiness == flakiness
    assert test.failure_count == failures


@pytest.mark.parametrize(
    "xml",
    [
        suite(case("F"), case("P")),
        suite('<testcase name="t"><flakyFailure/></testcase>'),
        suite('<testcase name="t"><flakyError/></testcase>'),
    ],
)
def test_in_run_retries_are_flaky(xml):
    test = jf.aggregate_runs([xml]).tests[0]
    assert test.outcomes == (jf.FLAKY_RUN,)
    assert test.classification == jf.FLAKY
    assert (test.flakiness, test.pass_rate, test.failure_count) == (1, 0, 1)


def test_absent_and_skipped_only():
    report = jf.aggregate_runs(
        [suite(case("S", "z"), case("S", "a")), suite(case("P", "b"))]
    )
    assert report.skipped_only == (("c", "a"), ("c", "z"))
    assert report.tests[0].outcomes == (jf.ABSENT, jf.PASSED)


@pytest.mark.parametrize(
    "xml", ["<testsuites/>", "<testsuite/>", "<testsuites><testsuite/></testsuites>"]
)
def test_empty_suites(xml):
    assert jf.parse_junit_run(xml) == ()
    report = jf.aggregate_runs([xml])
    assert report.tests == ()
    assert json.loads(jf.render_json(report))["tests"] == []
    assert "Never executed: 0." in jf.render_markdown(report)


def test_format_variants():
    xml = (
        '\ufeff<?xml version="1.0" encoding="UTF-8"?><!-- a --><!-- b -->'
        '<j:testsuites xmlns:j="urn:j"><j:testsuite name="outer">'
        '<j:testsuite><j:testcase name="a" time="1,234.5"/></j:testsuite>'
        '<j:testcase name="b" status="notrun"/>'
        '<j:testcase classname="k" name="c"><j:rerunError/></j:testcase>'
        "<system-out><![CDATA[<!DOCTYPE html><!ENTITY x>]]></system-out>"
        "</j:testsuite></j:testsuites>"
    )
    assert jf.parse_junit_run(xml) == (
        jf.CaseResult("outer", "a", jf.PASSED, Decimal("1234.5")),
        jf.CaseResult("outer", "b", jf.SKIPPED, None),
        jf.CaseResult("k", "c", jf.FAILED, None),
    )


@pytest.mark.parametrize(
    "xml",
    [
        '<!DOCTYPE testsuite [<!ENTITY x "y">]><testsuite>&x;</testsuite>',
        '<!DOCTYPE testsuite SYSTEM "file:///etc/passwd"><testsuite/>',
        '\ufeff<?xml version="1.0"?>\n<!-- c --><?pi?><!DOCTYPE testsuite><testsuite/>',
        '<!ENTITY x "y"><testsuite/>',
        "<!--c-->" * 200 + "<!DOCTYPE testsuite><testsuite/>",
    ],
)
def test_doctype_and_entity_rejected(xml):
    with pytest.raises(jf.JUnitSecurityError):
        jf.parse_junit_run(xml)
    with pytest.raises(jf.JUnitSecurityError):
        jf.aggregate_runs([suite(), xml])


@pytest.mark.parametrize(
    "xml",
    [
        "",
        " \n",
        "\ufeff",
        "<testsuite>",
        "<!-- open",
        "<?open",
        "<testsuite>\ud800</testsuite>",
        "<html/>",
        "<testsuites><testcase name='t'/></testsuites>",
        "<testsuite><testcase/></testsuite>",
        "<testsuite><testcase name='  '/></testsuite>",
    ],
)
def test_malformed_documents(xml):
    with pytest.raises(jf.JUnitFormatError):
        jf.parse_junit_run(xml)


@pytest.mark.parametrize(
    "time",
    ["", " ", "-1", "nan", "inf", "abc", "1,23", "1e100", "1000000000.1", "0" * 33],
)
def test_bad_time(time):
    with pytest.raises(jf.JUnitFormatError):
        jf.parse_junit_run(suite(case(time=time)))


@pytest.mark.parametrize("time", ["0", "1000000000", "0" * 32, ".5", "1e-99"])
def test_time_limits_accepted(time):
    assert jf.parse_junit_run(suite(case(time=time)))[0].duration == Decimal(time)


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case(time=str(value))) for value in range(count, 0, -1)]
    assert jf.aggregate_runs(runs).tests[0].duration_p95 == expected


def test_ranking_and_output():
    codes = {"z_flip": "PFP", "b_fail": "FFF", "a_fail": "FFF", "reg": "PPF"}
    runs = [
        suite(*(case(c[i], name, "0.500") for name, c in codes.items()))
        for i in range(3)
    ]
    report = jf.aggregate_runs(runs)
    names = [test.name for test in report.tests]
    assert names == ["z_flip", "a_fail", "b_fail", "reg"]
    text = jf.render_json(report)
    assert text == jf.render_json(jf.aggregate_runs(runs))
    assert text.endswith("\n")
    first = json.loads(text)["tests"][0]
    assert first["pass_rate"] == "2/3"
    assert first["flakiness"] == "1/1"
    assert first["duration_p95"] == "0.5"
    assert jf.render_markdown(report).splitlines()[2] == (
        "| 1 | c | z\\_flip | flaky | 1/1 | 1 | 2/3 | 0.5 |"
    )


def test_markdown_escapes_cells():
    report = jf.aggregate_runs([suite(case(name="a|b&#10;&lt;c"))])
    assert "| a\\|b &lt;c |" in jf.render_markdown(report)


@pytest.mark.parametrize("value", [None, 1, b"<testsuite/>"])
def test_parse_type_errors(value):
    with pytest.raises(TypeError):
        jf.parse_junit_run(value)


@pytest.mark.parametrize("value", [None, "<testsuite/>", b"x", {"<testsuite/>"}, [1]])
def test_aggregate_type_errors(value):
    with pytest.raises(TypeError):
        jf.aggregate_runs(value)


def test_aggregate_requires_a_run():
    with pytest.raises(ValueError):
        jf.aggregate_runs([])


@pytest.mark.parametrize("render", [jf.render_json, jf.render_markdown])
def test_render_type_error(render):
    with pytest.raises(TypeError):
        render({})


@pytest.mark.parametrize(
    ("factory", "args", "error"),
    [
        (jf.CaseResult, (1, "t", jf.PASSED, None), TypeError),
        (jf.CaseResult, ("c", " ", jf.PASSED, None), ValueError),
        (jf.CaseResult, ("c", "t", 1, None), TypeError),
        (jf.CaseResult, ("c", "t", jf.ABSENT, None), ValueError),
        (jf.CaseResult, ("c", "t", jf.PASSED, 1.0), TypeError),
        (jf.CaseResult, ("c", "t", jf.PASSED, Decimal("-1")), ValueError),
        (jf.TestReport, ("c", "t", [jf.PASSED], None), TypeError),
        (jf.TestReport, ("c", "t", ("x",), None), ValueError),
        (jf.TestReport, ("c", "t", (), None), ValueError),
        (jf.TestReport, ("c", "t", (jf.PASSED,), Decimal("NaN")), ValueError),
        (jf.FlakinessReport, (True, (), ()), TypeError),
        (jf.FlakinessReport, (0, (), ()), ValueError),
        (jf.FlakinessReport, (1, [], ()), TypeError),
        (jf.FlakinessReport, (1, (), [("c", "t")]), TypeError),
        (jf.FlakinessReport, (1, (), (("c", ""),)), ValueError),
        (jf.FlakinessReport, (1, (), (("c", "b"), ("c", "a"))), ValueError),
        (jf.FlakinessReport, (1, (), (("c", "a"), ("c", "a"))), ValueError),
        (
            jf.FlakinessReport,
            (2, (jf.TestReport("c", "t", (jf.PASSED,), None),), ()),
            ValueError,
        ),
        (
            jf.FlakinessReport,
            (
                1,
                (
                    jf.TestReport("c", "a", (jf.PASSED,), None),
                    jf.TestReport("c", "b", (jf.FAILED,), None),
                ),
                (),
            ),
            ValueError,
        ),
    ],
)
def test_record_validation(factory, args, error):
    with pytest.raises(error):
        factory(*args)
