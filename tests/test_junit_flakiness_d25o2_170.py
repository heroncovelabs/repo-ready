"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_d25o2_170 as jf


def case(name="t", body="", time=None, classname="C"):
    attr = "" if time is None else f' time="{time}"'
    return f'<testcase classname="{classname}" name="{name}"{attr}>{body}</testcase>'


def suite(*cases):
    return f"<testsuite>{''.join(cases)}</testsuite>"


BODIES = {"P": "", "F": "<failure/>", "E": "<error/>", "S": "<skipped/>",
          "R": "<flakyFailure/>"}


def history(pattern):
    report = jf.classify_runs([suite(case(body=BODIES[c])) for c in pattern])
    return report.tests[0]


@pytest.mark.parametrize(
    ("pattern", "expected", "flakiness", "rate"),
    [
        ("P", jf.STABLE_PASS, 0, Fraction(1)),
        ("PSP", jf.STABLE_PASS, 0, Fraction(1)),
        ("FE", jf.STABLE_FAIL, 0, Fraction(0)),
        ("PPF", jf.NEWLY_REGRESSED, 0, Fraction(2, 3)),
        ("PFSF", jf.NEWLY_REGRESSED, 0, Fraction(1, 3)),
        ("PFS", jf.NEWLY_REGRESSED, 0, Fraction(1, 2)),
        ("FP", jf.FLAKY, 1, Fraction(1, 2)),
        ("PFP", jf.FLAKY, 2, Fraction(2, 3)),
        ("R", jf.FLAKY, 1, Fraction(1)),
        ("PRF", jf.FLAKY, 2, Fraction(2, 3)),
    ],
)
def test_classification_across_runs(pattern, expected, flakiness, rate):
    test = history(pattern)
    assert test.classification == expected
    assert test.flakiness == flakiness
    assert test.pass_rate == rate


def test_skipped_only_test_is_listed_apart():
    report = jf.classify_runs([suite(case(body="<skipped/>"))] * 2)
    assert report.ranked == ()
    assert report.skipped_only[0].skipped == 2
    assert report.skipped_only[0].pass_rate is None
    assert report.skipped_only[0].duration_p95 is None
    assert json.loads(jf.render_json(report))["skipped_only"] == [
        {"classname": "C", "name": "t", "skipped": 2}
    ]
    text = jf.render_markdown(report)
    assert "No executed tests." in text
    assert "| C | t | 2 |" in text


@pytest.mark.parametrize(
    "xml",
    ["<testsuite/>", "<testsuites/>", "<testsuites><testsuite/></testsuites>"],
)
def test_empty_suites(xml):
    assert jf.parse_junit_xml(xml) == ()
    report = jf.classify_runs([xml])
    assert (report.run_count, report.tests) == (1, ())
    assert json.loads(jf.render_json(report))["tests"] == []
    assert "No executed tests." in jf.render_markdown(report)


def test_nesting_namespaces_bom_and_declaration():
    xml = (
        '\ufeff<?xml version="1.0" encoding="UTF-8"?>'
        '<testsuites xmlns="urn:x"><testsuite><testsuite>'
        '<testcase name="a"/></testsuite><testcase name="b"/>'
        "<properties><testcase name='ignored'/></properties>"
        "</testsuite></testsuites>"
    )
    assert [c.name for c in jf.parse_junit_xml(xml)] == ["a", "b"]


@pytest.mark.parametrize(
    ("body", "outcome", "retried"),
    [
        ("<error/>", jf.FAILED, False),
        ("<rerunFailure/>", jf.FAILED, False),
        ("<rerunError/>", jf.FAILED, False),
        ("<flakyError/>", jf.PASSED, True),
        ("<failure/><flakyFailure/>", jf.FAILED, False),
        ("<skipped/><failure/>", jf.FAILED, False),
        ("<system-out>&lt;!DOCTYPE x&gt;</system-out>", jf.PASSED, False),
        ("<system-out><![CDATA[<!ENTITY a 'b'>]]></system-out>", jf.PASSED, False),
    ],
)
def test_outcomes(body, outcome, retried):
    (result,) = jf.parse_junit_xml(suite(case(body=body)))
    assert (result.outcome, result.retried) == (outcome, retried)


@pytest.mark.parametrize(
    "xml",
    [
        "<!DOCTYPE testsuite><testsuite/>",
        '<!DOCTYPE testsuite [<!ENTITY a "aaaa">]><testsuite>&a;</testsuite>',
        '<?xml version="1.0"?><!-- c --><!DOCTYPE testsuite SYSTEM "file:///x">'
        "<testsuite/>",
    ],
)
def test_doctype_and_entities_rejected(xml):
    with pytest.raises(jf.UnsafeXMLError):
        jf.parse_junit_xml(xml)
    with pytest.raises(jf.UnsafeXMLError):
        jf.classify_runs(["<testsuite/>", xml])


@pytest.mark.parametrize(
    "xml",
    [
        "",
        "  \n",
        "<testsuite>",
        "<testsuite>&undefined;</testsuite>",
        '<!ENTITY a "b"><testsuite/>',
        "<testsuite>\ud800</testsuite>",
        "<html/>",
        "<testcase name='a'/>",
        "<testsuite><testcase/></testsuite>",
        "<testsuite><testcase name='  '/></testsuite>",
    ],
)
def test_malformed_reports(xml):
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_xml(xml)


@pytest.mark.parametrize(
    "time",
    ["", "abc", "-1", "nan", "inf", "1,000", "1000000000.1", "1e1000", "1e-101"],
)
def test_invalid_time(time):
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_xml(suite(case(time=time)))


@pytest.mark.parametrize("time", ["0", ".5", "2.", "1.0E-4", "1000000000", "1e-100"])
def test_valid_time(time):
    (result,) = jf.parse_junit_xml(suite(case(time=time)))
    assert result.duration == Decimal(time)


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case(time=i)) for i in range(count, 0, -1)]
    assert jf.classify_runs(runs).tests[0].duration_p95 == expected


def test_p95_ignores_skipped_and_missing_times():
    runs = [
        suite(case(time="1")),
        suite(case(body="<skipped/>", time="9")),
        suite(case()),
    ]
    assert jf.classify_runs(runs).tests[0].duration_p95 == 1


def test_repeats_within_a_run_are_merged():
    run = suite(
        case(body="<failure/>", time="0.1"),
        case(time="0.2"),
        case(body="<skipped/>", time="5"),
    )
    (test,) = jf.classify_runs([run]).tests
    (merged,) = test.observations
    assert (merged.outcome, merged.retried) == (jf.FAILED, True)
    assert merged.duration == Decimal("0.3")
    assert test.classification == jf.FLAKY


def test_repeated_time_sum_limit():
    half = case(time="500000000")
    jf.classify_runs([suite(half, half)])
    with pytest.raises(jf.JUnitParseError):
        jf.classify_runs([suite(half, case(time="500000000.1"))])


def ranking_runs():
    def run(flaky, broken, ok):
        return suite(
            case("ok", BODIES[ok], "1.50"),
            case("broken", BODIES[broken]),
            case("wobbly", BODIES[flaky]),
            case("regressed", BODIES["F" if flaky == "F" else "P"]),
        )

    return [run("P", "F", "P"), run("P", "F", "P"), run("F", "F", "P")]


def test_ranking_and_json():
    report = jf.classify_runs(ranking_runs() + [ranking_runs()[0]])
    text = jf.render_json(report)
    assert text == jf.render_json(report)
    assert text.endswith("\n")
    rows = json.loads(text)["tests"]
    # "regressed" passed again in the last run, so it is flaky too.
    assert [r["name"] for r in rows] == ["regressed", "wobbly", "broken", "ok"]
    assert rows[0] == {
        "rank": 1,
        "classname": "C",
        "name": "regressed",
        "classification": "flaky",
        "flakiness": 2,
        "failures": 1,
        "passes": 3,
        "skipped": 0,
        "pass_rate": "3/4",
        "duration_p95_seconds": None,
    }
    assert rows[3]["duration_p95_seconds"] == "1.5"
    assert list(rows[0]) == sorted(rows[0])


def test_failure_count_breaks_ties():
    report = jf.classify_runs(ranking_runs())
    assert [t.name for t in report.ranked] == ["broken", "regressed", "wobbly", "ok"]


def test_markdown_table_and_escaping():
    xml = suite(case("a|b&#10;&lt;i&gt;", time="0.0", classname="m_x"))
    assert jf.render_markdown(jf.classify_runs([xml])) == (
        "# Flaky test triage\n\nRuns: 1\n\n"
        "| Rank | Class | Test | Classification | Flakiness | Failures "
        "| Pass rate | p95 (s) |\n"
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |\n"
        "| 1 | m\\_x | a\\|b &lt;i&gt; | stable_pass | 0 | 0 | 1/1 | 0 |\n"
    )


@pytest.mark.parametrize("value", [None, 1, b"<testsuite/>"])
def test_parse_type_errors(value):
    with pytest.raises(TypeError):
        jf.parse_junit_xml(value)


@pytest.mark.parametrize(
    "value",
    [None, "<testsuite/>", b"x", bytearray(b"x"), {"<testsuite/>"}, [None]],
)
def test_runs_type_errors(value):
    with pytest.raises(TypeError):
        jf.classify_runs(value)


def test_empty_runs_rejected():
    with pytest.raises(ValueError):
        jf.classify_runs([])


@pytest.mark.parametrize("render", [jf.render_json, jf.render_markdown])
def test_render_type_errors(render):
    with pytest.raises(TypeError):
        render({})


OK = jf.CaseResult("C", "t", jf.PASSED)
HISTORY = jf.TestHistory("C", "t", (OK,))


@pytest.mark.parametrize(
    ("factory", "error"),
    [
        (lambda: jf.CaseResult(None, "t", jf.PASSED), TypeError),
        (lambda: jf.CaseResult("C", 1, jf.PASSED), TypeError),
        (lambda: jf.CaseResult("C", " ", jf.PASSED), ValueError),
        (lambda: jf.CaseResult("C", "t", None), TypeError),
        (lambda: jf.CaseResult("C", "t", "ok"), ValueError),
        (lambda: jf.CaseResult("C", "t", jf.PASSED, 1), TypeError),
        (lambda: jf.CaseResult("C", "t", jf.SKIPPED, True), ValueError),
        (lambda: jf.CaseResult("C", "t", jf.PASSED, False, 1.0), TypeError),
        (lambda: jf.CaseResult("C", "t", jf.PASSED, False, Decimal(-1)), ValueError),
        (lambda: jf.TestHistory("C", "t", [OK]), TypeError),
        (lambda: jf.TestHistory("C", "t", ()), ValueError),
        (lambda: jf.TestHistory("C", "u", (OK,)), ValueError),
        (lambda: jf.FlakinessReport(True, ()), TypeError),
        (lambda: jf.FlakinessReport(0, ()), ValueError),
        (lambda: jf.FlakinessReport(1, [HISTORY]), TypeError),
        (lambda: jf.FlakinessReport(2, (HISTORY, HISTORY)), ValueError),
        (
            lambda: jf.FlakinessReport(1, (jf.TestHistory("C", "t", (OK, OK)),)),
            ValueError,
        ),
    ],
)
def test_record_validation(factory, error):
    with pytest.raises(error):
        factory()
