"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_m23_b01 as jf

PASS = ""
FAIL = "<failure/>"
SKIP = "<skipped/>"


def case(name="t", body=PASS, time=None, classname="c"):
    timing = "" if time is None else f' time="{time}"'
    return f'<testcase classname="{classname}" name="{name}"{timing}>{body}</testcase>'


def suite(*cases):
    return f"<testsuite>{''.join(cases)}</testsuite>"


def history(*bodies):
    return jf.classify_runs([suite(case(body=body)) for body in bodies])


@pytest.mark.parametrize(
    "bodies, expected, flakiness",
    [
        ((PASS, PASS), jf.STABLE_PASS, Fraction(0)),
        ((FAIL, "<error/>"), jf.STABLE_FAIL, Fraction(0)),
        ((PASS, PASS, FAIL), jf.NEWLY_REGRESSED, Fraction(0)),
        ((PASS, FAIL, FAIL), jf.NEWLY_REGRESSED, Fraction(0)),
        ((PASS, SKIP, FAIL), jf.NEWLY_REGRESSED, Fraction(0)),
        ((PASS, FAIL, PASS), jf.FLAKY, Fraction(1)),
        ((FAIL, FAIL, PASS), jf.FLAKY, Fraction(1, 2)),
        (("<flakyFailure/>",), jf.FLAKY, Fraction(1)),
        ((PASS, "<flakyError/>"), jf.FLAKY, Fraction(1)),
        (("<rerunFailure/>",), jf.STABLE_FAIL, Fraction(0)),
        (("<rerunError/>",), jf.STABLE_FAIL, Fraction(0)),
    ],
)
def test_transitions(bodies, expected, flakiness):
    (test,) = history(*bodies).tests
    assert test.classification == expected
    assert test.flakiness == flakiness


def test_exact_pass_rate_and_skip_counts():
    (test,) = history(PASS, FAIL, SKIP, PASS).tests
    assert test.pass_rate == Fraction(2, 3)
    assert (test.passed, test.failed, test.skipped) == (2, 1, 1)


def test_skipped_only_and_notrun():
    notrun = '<testsuite><testcase name="n" status="notrun"/></testsuite>'
    report = jf.classify_runs([suite(case(body=SKIP)), notrun])
    assert report.tests == ()
    assert report.skipped_only == (("", "n"), ("c", "t"))
    assert "## Skipped only" in jf.render_markdown(report)


@pytest.mark.parametrize("count, expected", [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case(time=i)) for i in range(count, 0, -1)]
    assert jf.classify_runs(runs).tests[0].duration_p95 == expected


def test_p95_ignores_skipped_and_missing_times():
    runs = [suite(case(body=SKIP, time=9)), suite(case()), suite(case(time="0.10"))]
    report = jf.classify_runs(runs)
    assert report.tests[0].duration_p95 == Decimal("0.1")
    assert json.loads(jf.render_json(report))["tests"][0]["duration_p95"] == "0.1"
    assert history(PASS).tests[0].duration_p95 is None


def test_duplicates_merge_within_a_run():
    run = suite(case(time="0.1"), case(body=FAIL, time="0.2"), case(body=SKIP))
    (test,) = jf.classify_runs([run]).tests
    assert (test.failed, test.passed) == (1, 0)
    assert test.duration_p95 == Decimal("0.3")


@pytest.mark.parametrize(
    "document",
    [
        "<testsuites/>",
        "<testsuite/>",
        "<testsuites><testsuite/></testsuites>",
        '\ufeff<?xml version="1.0" encoding="UTF-8"?><testsuite/>',
    ],
)
def test_empty_suites(document):
    report = jf.classify_runs([document])
    assert (report.tests, report.skipped_only) == ((), ())
    assert json.loads(jf.render_json(report)) == {
        "runs": 1,
        "skipped_only": [],
        "tests": [],
    }
    assert jf.render_markdown(report).endswith("| --- |\n")


def test_nested_and_namespaced_suites():
    document = (
        '<testsuites xmlns="urn:x"><testsuite><testsuite>'
        f"{case('a')}</testsuite>{case('b')}</testsuite></testsuites>"
    )
    assert [c.name for c in jf.parse_junit_xml(document)] == ["a", "b"]


@pytest.mark.parametrize(
    "document",
    [
        "<!DOCTYPE testsuite><testsuite/>",
        '<!DOCTYPE t [<!ENTITY a "aaaa">]><testsuite>&a;</testsuite>',
        '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuite/>',
        '<?xml version="1.0"?><!-- x --><!DOCTYPE t><testsuite/>',
        '<!ENTITY a "b"><testsuite/>',
    ],
)
def test_entity_rejection(document):
    with pytest.raises(ValueError, match="run 0: DOCTYPE and ENTITY"):
        jf.classify_runs([document])


def test_declaration_text_as_data_is_allowed():
    body = "<system-out><![CDATA[<!DOCTYPE html>]]></system-out><!-- <!ENTITY -->"
    assert len(jf.parse_junit_xml(suite(case(body=body)))) == 1


@pytest.mark.parametrize(
    "document",
    [
        "",
        "  \n",
        "<testsuite>",
        "<testsuite><!-- ",
        "<testsuite>\ud800</testsuite>",
        "<html/>",
        "<testsuites><testcase name='a'/></testsuites>",
        "<testsuite><testcase/></testsuite>",
        suite(case(name="  ")),
        suite(case(time="")),
        suite(case(time="-1")),
        suite(case(time="nan")),
        suite(case(time="inf")),
        suite(case(time="1,000")),
        suite(case(time="1e100")),
        suite(case(time="1000000000.1")),
        suite(case(time="1" * 33)),
    ],
)
def test_invalid_documents(document):
    with pytest.raises(ValueError):
        jf.parse_junit_xml(document)


@pytest.mark.parametrize("time", ["0", "1000000000", "1" + " " * 40, "0." + "1" * 30])
def test_time_limits_accepted(time):
    assert jf.parse_junit_xml(suite(case(time=time)))[0].duration is not None


def test_document_size_limit():
    document = "<testsuite/>".ljust(jf.MAX_DOCUMENT_CHARS)
    assert jf.parse_junit_xml(document) == ()
    with pytest.raises(ValueError, match="exceeds"):
        jf.parse_junit_xml(document + " ")


def test_run_count_limits():
    assert jf.classify_runs(["<testsuite/>"] * jf.MAX_RUNS).runs == jf.MAX_RUNS
    for runs in ([], ["<testsuite/>"] * (jf.MAX_RUNS + 1)):
        with pytest.raises(ValueError):
            jf.classify_runs(runs)


@pytest.mark.parametrize("runs", [None, "<testsuite/>", b"x", {"<testsuite/>"}, [b"x"]])
def test_wrong_run_types(runs):
    with pytest.raises(TypeError):
        jf.classify_runs(runs)


@pytest.mark.parametrize(
    "function", [jf.parse_junit_xml, jf.render_json, jf.render_markdown]
)
def test_wrong_argument_type(function):
    with pytest.raises(TypeError):
        function(None)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"classname": None}, TypeError),
        ({"name": " "}, ValueError),
        ({"status": "other"}, ValueError),
        ({"status": 1}, TypeError),
        ({"duration": 1.0}, TypeError),
        ({"duration": Decimal("-1")}, ValueError),
        ({"duration": Decimal("NaN")}, ValueError),
        ({"status": jf.FAILED, "retried": True}, ValueError),
    ],
)
def test_case_result_validation(kwargs, error):
    values = {"classname": "c", "name": "t", "status": jf.PASSED, **kwargs}
    with pytest.raises(error):
        jf.CaseResult(**values)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"passed": True}, TypeError),
        ({"passed": -1}, ValueError),
        ({"passed": jf.MAX_RUNS + 1}, ValueError),
        ({"passed": 0}, ValueError),
        ({"classification": "other"}, ValueError),
        ({"classification": jf.STABLE_FAIL}, ValueError),
        ({"flakiness": 0.5}, TypeError),
        ({"flakiness": Fraction(2)}, ValueError),
    ],
)
def test_triage_validation(kwargs, error):
    values = {
        "classname": "c",
        "name": "t",
        "classification": jf.STABLE_PASS,
        "passed": 1,
        "failed": 0,
        "skipped": 0,
        "retried": 0,
        "flakiness": Fraction(0),
        "duration_p95": None,
        **kwargs,
    }
    with pytest.raises(error):
        jf.TestTriage(**values)


@pytest.mark.parametrize(
    "args, error",
    [
        ((0, (), ()), ValueError),
        ((1, [], ()), TypeError),
        ((1, (None,), ()), TypeError),
        ((1, (), ("ab",)), TypeError),
        ((1, (), (("", "b"), ("", "a"))), ValueError),
        ((1, (), (("", "a"), ("", "a"))), ValueError),
    ],
)
def test_report_validation(args, error):
    with pytest.raises(error):
        jf.TriageReport(*args)


def test_report_limits_and_consistency():
    assert jf.TriageReport(1, (), ()).runs == 1
    assert jf.TriageReport(jf.MAX_RUNS, (), ()).runs == jf.MAX_RUNS
    with pytest.raises(ValueError):
        jf.TriageReport(jf.MAX_RUNS + 1, (), ())
    two_runs = history(PASS, PASS).tests
    with pytest.raises(ValueError, match="more outcomes"):
        jf.TriageReport(1, two_runs, ())
    ranked = jf.classify_runs([suite(case("a"), case("b"))]).tests
    with pytest.raises(ValueError, match="rank order"):
        jf.TriageReport(1, ranked[::-1], ())
    with pytest.raises(ValueError, match="flakiness"):
        jf.TestTriage("c", "t", jf.STABLE_PASS, 1, 0, 0, 0, Fraction(-1), None)


def test_ranking_and_deterministic_output():
    runs = [
        suite(case("ok"), case("broken", FAIL), case("half", FAIL), case("flip")),
        suite(case("flip", FAIL), case("half", FAIL), case("broken", FAIL), case("ok")),
        suite(case("ok"), case("broken", FAIL), case("half"), case("flip")),
    ]
    report = jf.classify_runs(runs)
    assert [t.name for t in report.tests] == ["flip", "half", "broken", "ok"]
    output = jf.render_json(report)
    assert output == jf.render_json(jf.classify_runs(runs))
    first = json.loads(output)["tests"][0]
    assert (first["rank"], first["pass_rate"], first["flakiness"]) == (1, "2/3", "1/1")
    assert jf.render_markdown(report).splitlines()[4] == (
        "| 1 | c | flip | flaky | 1/1 | 1 | 2 | 0 | 2/3 | - |"
    )


def test_markdown_escapes_names():
    report = jf.classify_runs([suite(case(name="a|b&#10;c"))])
    assert "| a\\|b\\\\nc |" in jf.render_markdown(report)
