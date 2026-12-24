"""Tests for the multi-run JUnit flaky-test classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_m23_b01 as jf


def case(name="t", body="", attrs="", classname="C"):
    return f'<testcase classname="{classname}" name="{name}" {attrs}>{body}</testcase>'


def suite(*cases):
    return f"<testsuite>{''.join(cases)}</testsuite>"


BODIES = {"P": "", "F": "<failure/>", "E": "<error/>", "S": "<skipped/>"}


def history(pattern):
    docs = [suite() if c == "-" else suite(case(body=BODIES[c])) for c in pattern]
    return jf.classify_runs(docs).tests[0]


@pytest.mark.parametrize(
    ("pattern", "expected", "flakiness", "pass_rate"),
    [
        ("P", jf.STABLE_PASS, Fraction(0), Fraction(1)),
        ("F", jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("PSP", jf.STABLE_PASS, Fraction(0), Fraction(1)),
        ("FEF", jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("PF", jf.NEWLY_REGRESSED, Fraction(1), Fraction(1, 2)),
        ("PPSF-F", jf.NEWLY_REGRESSED, Fraction(1, 3), Fraction(1, 2)),
        ("FP", jf.FLAKY, Fraction(1), Fraction(1, 2)),
        ("PFP", jf.FLAKY, Fraction(1), Fraction(2, 3)),
        ("PFPF", jf.FLAKY, Fraction(1), Fraction(1, 2)),
    ],
)
def test_transitions(pattern, expected, flakiness, pass_rate):
    test = history(pattern)
    assert test.classification == expected
    assert test.flakiness == flakiness
    assert test.pass_rate == pass_rate


def test_skipped_only():
    report = jf.classify_runs([suite(case(body="<skipped/>"))] * 2)
    test = report.skipped_only[0]
    assert report.ranked == ()
    assert (test.classification, test.pass_rate, test.skips) == (None, None, 2)
    assert test.duration_p95 is None
    assert "## Skipped only" in jf.render_markdown(report)


@pytest.mark.parametrize("status", ["notrun", "disabled", "skipped"])
def test_status_attribute_skips(status):
    doc = suite(case(attrs=f'status="{status}"'))
    assert jf.parse_junit_xml(doc)[0].outcome == jf.SKIPPED


@pytest.mark.parametrize("tag", ["flakyFailure", "flakyError"])
def test_retried_run_is_flaky(tag):
    test = jf.classify_runs([suite(case(body=f"<{tag}/>"))]).tests[0]
    assert (test.classification, test.flakiness, test.pass_rate) == (
        jf.FLAKY,
        1,
        1,
    )


def test_duplicates_merge_with_failure_and_summed_time():
    doc = suite(
        case(attrs='time="0.1"'), case(body="<error/>", attrs='time="0.2"')
    )
    (result,) = jf.parse_junit_xml(doc)
    assert (result.outcome, result.duration) == (jf.FAILED, Decimal("0.3"))


def test_merged_duration_over_limit():
    big = case(attrs=f'time="{jf.MAX_DURATION_SECONDS}"')
    with pytest.raises(jf.JUnitFlakinessError):
        jf.parse_junit_xml(suite(big, case(attrs='time="1"')))


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    docs = [suite(case(attrs=f'time="{i}"')) for i in range(count, 0, -1)]
    assert jf.classify_runs(docs).tests[0].duration_p95 == expected


@pytest.mark.parametrize(
    "doc",
    [
        "<testsuites/>",
        "<testsuite/>",
        "<testsuites><testsuite/></testsuites>",
        "\ufeff<testsuite/>",
    ],
)
def test_empty_suites(doc):
    assert jf.parse_junit_xml(doc) == ()
    report = jf.classify_runs([doc])
    assert json.loads(jf.render_json(report))["tests"] == []
    assert jf.render_markdown(report).endswith("---: |\n")


def test_nested_namespaced_suites():
    doc = (
        '<j:testsuites xmlns:j="urn:j"><j:testsuite><j:testsuite>'
        '<j:testcase name="n"><j:failure/></j:testcase>'
        "</j:testsuite></j:testsuite></j:testsuites>"
    )
    (result,) = jf.parse_junit_xml(doc)
    assert (result.classname, result.name, result.outcome) == ("", "n", jf.FAILED)


@pytest.mark.parametrize(
    "doc",
    [
        "<!DOCTYPE testsuite><testsuite/>",
        '<!DOCTYPE t [<!ENTITY a "aaaa">]><testsuite>&a;</testsuite>',
        '<?xml version="1.0"?><!-- c --><!DOCTYPE t SYSTEM "file:///x"><testsuite/>',
    ],
)
def test_doctype_and_entity_rejected(doc):
    with pytest.raises(jf.UnsafeXMLError):
        jf.parse_junit_xml(doc)
    with pytest.raises(jf.UnsafeXMLError, match="run 1"):
        jf.classify_runs(["<testsuite/>", doc])


def test_doctype_text_in_cdata_is_data():
    doc = suite(case(body="<system-out><![CDATA[<!DOCTYPE html>]]></system-out>"))
    assert jf.parse_junit_xml(doc)[0].outcome == jf.PASSED


@pytest.mark.parametrize(
    "doc",
    [
        "",
        "  \n",
        "<testsuite>",
        "<testsuite><!ENTITY a 'b'></testsuite>",
        "<testsuite>\ud800</testsuite>",
        "<x:testsuite/>",
        "<html/>",
        "<testcase name='a'/>",
        "<testsuites><testcase name='a'/></testsuites>",
        "<testsuite><properties><testcase name='a'/></properties></testsuite>",
        "<testsuite><testcase/></testsuite>",
        "<testsuite><testcase name=' '/></testsuite>",
    ],
)
def test_invalid_documents(doc):
    with pytest.raises(jf.JUnitFlakinessError):
        jf.parse_junit_xml(doc)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0", "0"),
        (".5", "0.5"),
        ("1,234.50", "1234.5"),
        ("1e-3", "0.001"),
        (str(jf.MAX_DURATION_SECONDS), str(jf.MAX_DURATION_SECONDS)),
        ("1e-30", "0." + "0" * 29 + "1"),
        ("0" * (jf.MAX_TIME_CHARS - 1) + "1", "1"),
    ],
)
def test_valid_times(value, expected):
    report = jf.classify_runs([suite(case(attrs=f'time="{value}"'))])
    row = json.loads(jf.render_json(report))["tests"][0]
    assert row["duration_p95_seconds"] == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "-1",
        "nan",
        "inf",
        "abc",
        "1,23",
        "1000000000.1",
        "1e-31",
        "1e99999999999999999999",
        "0" * jf.MAX_TIME_CHARS + "1",
    ],
)
def test_invalid_times(value):
    with pytest.raises(jf.JUnitFlakinessError):
        jf.parse_junit_xml(suite(case(attrs=f'time="{value}"')))


@pytest.mark.parametrize("value", [None, b"<testsuite/>", 1])
def test_parse_type_errors(value):
    with pytest.raises(TypeError):
        jf.parse_junit_xml(value)


@pytest.mark.parametrize("value", [None, "<testsuite/>", b"x", {"a"}, [1]])
def test_classify_type_errors(value):
    with pytest.raises(TypeError):
        jf.classify_runs(value)


def test_no_runs():
    with pytest.raises(jf.JUnitFlakinessError):
        jf.classify_runs([])


@pytest.mark.parametrize("render", [jf.render_json, jf.render_markdown])
def test_render_type_error(render):
    with pytest.raises(TypeError):
        render({})


@pytest.mark.parametrize(
    ("factory", "error"),
    [
        (lambda: jf.CaseResult(None, "t", jf.PASSED), TypeError),
        (lambda: jf.CaseResult("", "t", jf.PASSED, 1.0), TypeError),
        (lambda: jf.CaseResult("", "t", jf.PASSED, retried=1), TypeError),
        (lambda: jf.CaseResult("", " ", jf.PASSED), jf.JUnitFlakinessError),
        (lambda: jf.CaseResult("", "t", "odd"), jf.JUnitFlakinessError),
        (
            lambda: jf.CaseResult("", "t", jf.FAILED, retried=True),
            jf.JUnitFlakinessError,
        ),
        (
            lambda: jf.CaseResult("", "t", jf.PASSED, Decimal("NaN")),
            jf.JUnitFlakinessError,
        ),
        (lambda: jf.TestHistory("", 1, ()), TypeError),
        (lambda: jf.TestHistory("", "t", [None]), TypeError),
        (lambda: jf.TestHistory("", "t", (None,)), jf.JUnitFlakinessError),
        (
            lambda: jf.TestHistory("", "t", (jf.CaseResult("", "u", jf.PASSED),)),
            jf.JUnitFlakinessError,
        ),
        (lambda: jf.TriageReport(True, ()), TypeError),
        (lambda: jf.TriageReport(1, []), TypeError),
        (lambda: jf.TriageReport(0, ()), jf.JUnitFlakinessError),
    ],
)
def test_model_validation(factory, error):
    with pytest.raises(error):
        factory()


def test_report_consistency_validation():
    test = history("P")
    assert jf.TriageReport(1, (test,)).ranked == (test,)
    for run_count, tests in ((2, (test,)), (1, (test, test))):
        with pytest.raises(jf.JUnitFlakinessError):
            jf.TriageReport(run_count, tests)


def test_ranking_and_exact_output():
    def run(a, b, c, d):
        return suite(
            case("stable", BODIES[a]),
            case("broken", BODIES[b]),
            case("regressed", BODIES[c]),
            case("wobbly", BODIES[d]),
        )

    docs = [run("P", "F", "P", "P"), run("P", "F", "P", "F"), run("P", "F", "F", "P")]
    report = jf.classify_runs(docs)
    payload = json.loads(jf.render_json(report))
    assert [t["name"] for t in payload["tests"]] == [
        "wobbly",
        "regressed",
        "broken",
        "stable",
    ]
    assert payload["summary"] == {
        "stable_pass": 1,
        "stable_fail": 1,
        "flaky": 1,
        "newly_regressed": 1,
    }
    assert payload["tests"][0]["pass_rate"] == "2/3"
    assert payload["tests"][0]["history"] == ["passed", "failed", "passed"]
    assert "| 1 | C | wobbly | flaky | 1/1 | 1 | 2/3 | - |" in jf.render_markdown(
        report
    )
    assert jf.render_json(report) == jf.render_json(jf.classify_runs(docs))


def test_markdown_escaping():
    doc = suite(case("a|b&#10;&lt;c&gt;"))
    assert "a\\|b\\\\n&lt;c&gt;" in jf.render_markdown(jf.classify_runs([doc]))
