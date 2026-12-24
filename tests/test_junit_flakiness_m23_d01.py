"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_m23_d01 as jf


def case(name="t", body="", attrs=""):
    return f'<testcase classname="c" name="{name}" {attrs}>{body}</testcase>'


def suite(*cases):
    return f"<testsuite>{''.join(cases)}</testsuite>"


P = suite(case())
F = suite(case(body="<failure/>"))
S = suite(case(body="<skipped/>"))


def only(*documents):
    (test,) = jf.analyze_junit_runs(list(documents)).tests
    return test


@pytest.mark.parametrize(
    "documents, expected, rate, flakiness",
    [
        ((P, P, P), jf.STABLE_PASS, Fraction(1), Fraction(0)),
        ((F, F), jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ((P,), jf.STABLE_PASS, Fraction(1), Fraction(0)),
        ((F,), jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ((P, P, F), jf.NEWLY_REGRESSED, Fraction(2, 3), Fraction(0)),
        ((P, F, S, F), jf.NEWLY_REGRESSED, Fraction(1, 3), Fraction(0)),
        ((F, P), jf.FLAKY, Fraction(1, 2), Fraction(1)),
        ((P, F, P, P), jf.FLAKY, Fraction(3, 4), Fraction(2, 3)),
        ((F, P, F), jf.FLAKY, Fraction(1, 3), Fraction(1)),
    ],
)
def test_transitions(documents, expected, rate, flakiness):
    test = only(*documents)
    assert test.classification == expected
    assert test.pass_rate == rate
    assert test.flakiness == flakiness


@pytest.mark.parametrize("tag", ["flakyFailure", "flakyError"])
def test_surefire_retry_is_flaky(tag):
    test = only(suite(case(body=f"<{tag}/>")))
    assert (test.classification, test.passes, test.retried_runs) == (jf.FLAKY, 1, 1)
    assert test.flakiness == 1


@pytest.mark.parametrize("tag", ["failure", "error", "rerunFailure", "rerunError"])
def test_failure_tags(tag):
    assert jf.parse_junit_run(suite(case(body=f"<{tag}/>")))[0].outcome == jf.FAILED


@pytest.mark.parametrize(
    "attrs",
    ['status="notrun"', 'status="skipped"', 'status="disabled"',
     'result="skipped"', 'result="suppressed"'],
)
def test_skip_attributes(attrs):
    assert jf.parse_junit_run(suite(case(attrs=attrs)))[0].outcome == jf.SKIPPED


def test_skipped_only_tests_are_listed_separately():
    report = jf.analyze_junit_runs([S, S])
    assert report.ranked == ()
    assert report.skipped_only[0].skips == 2
    assert report.skipped_only[0].pass_rate is None
    assert json.loads(jf.render_json(report))["skipped_only"] == [
        {"classname": "c", "name": "t", "skips": 2}
    ]
    markdown = jf.render_markdown(report)
    assert "No executed tests." in markdown
    assert "| c | t | 2 |" in markdown


@pytest.mark.parametrize(
    "document", ["<testsuite/>", "<testsuites/>", "<testsuites><testsuite/></testsuites>"]
)
def test_empty_suites(document):
    report = jf.analyze_junit_runs([document])
    assert report.tests == ()
    assert json.loads(jf.render_json(report)) == {
        "run_count": 1, "tests": [], "skipped_only": []
    }
    assert "No executed tests." in jf.render_markdown(report)


def test_duplicates_within_a_run_merge():
    test = only(suite(case(attrs='time="0.1"', body="<failure/>"), case(attrs='time="0.2"')))
    assert (test.failures, test.retried_runs, test.classification) == (1, 1, jf.FLAKY)
    assert test.duration_p95 == Decimal("0.3")


def test_combined_duration_limit():
    half = case(attrs='time="500000000"')
    assert only(suite(half, half)).duration_p95 == jf.MAX_DURATION_SECONDS
    with pytest.raises(ValueError):
        only(suite(half, case(attrs='time="500000001"')))


@pytest.mark.parametrize("count, expected", [(1, 1), (20, 19), (21, 20), (100, 95)])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case(attrs=f'time="{i}"')) for i in range(count, 0, -1)]
    assert only(*runs).duration_p95 == expected


def test_p95_ignores_missing_and_skipped_durations():
    skipped = suite(case(body="<skipped/>", attrs='time="9"'))
    assert only(P, skipped).duration_p95 is None
    assert only(suite(case(attrs='time="2"')), skipped, P).duration_p95 == 2


@pytest.mark.parametrize(
    "text, expected",
    [("0", "0"), (" 1.5 ", "1.5"), (".5", "0.5"), ("2.", "2"), ("1,234.5", "1234.5"),
     ("1.0E-3", "0.001"), ("1000000000", "1000000000"),
     ("0." + "0" * 29 + "1", "0." + "0" * 29 + "1")],
)
def test_valid_times(text, expected):
    (result,) = jf.parse_junit_run(suite(case(attrs=f'time="{text}"')))
    assert result.duration == Decimal(expected)


@pytest.mark.parametrize(
    "text",
    ["", "x", "-1", "+1", "nan", "inf", "1,23", "1e99999", "0e999",
     "1000000000.1", "0." + "0" * 30 + "1"],
)
def test_invalid_times(text):
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_run(suite(case(attrs=f'time="{text}"')))


@pytest.mark.parametrize(
    "document",
    [
        "<!DOCTYPE testsuite><testsuite/>",
        '<!DOCTYPE t [<!ENTITY a "aa"><!ENTITY b "&a;&a;">]><testsuite>&b;</testsuite>',
        '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]><testsuite>&x;</testsuite>',
        "<?xml version='1.0'?><!-- c --><!DOCTYPE testsuite><testsuite/>",
        "<!DOCTYPE testsuite><testsuite/>".encode("utf-16"),
    ],
)
def test_doctype_and_entities_rejected(document):
    with pytest.raises(jf.JUnitSecurityError):
        jf.parse_junit_run(document)
    with pytest.raises(jf.JUnitSecurityError, match="run 1"):
        jf.analyze_junit_runs([P, document])


@pytest.mark.parametrize(
    "document",
    ["", "  \n", b"", "<testsuite>", "<html/>", "<testsuite>&x;</testsuite>",
     '<?xml version="1.0" encoding="nope"?><testsuite/>'.encode(),
     "<testsuite><testcase/></testsuite>", suite(case(name="  ")), "<a>\ud800</a>"],
)
def test_malformed_documents(document):
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_run(document)


def test_accepted_forms():
    text = '<testsuite xmlns="urn:x"><!-- <!DOCTYPE x> -->' + case() + "</testsuite>"
    assert len(jf.parse_junit_run(text)) == 1
    assert len(jf.parse_junit_run("\ufeff" + P)) == 1
    assert len(jf.parse_junit_run(P.encode("utf-16"))) == 1
    nested = f"<testsuites><testsuite>{P}</testsuite></testsuites>"
    assert len(jf.parse_junit_run(nested)) == 1


def test_document_size_limit():
    padding = " " * (jf.MAX_DOCUMENT_SIZE - len("<testsuite/>"))
    assert jf.parse_junit_run("<testsuite/>" + padding) == ()
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_run("<testsuite/>" + padding + " ")


def test_run_count_limits():
    assert jf.aggregate_runs([[]] * jf.MAX_RUNS).run_count == jf.MAX_RUNS
    for function in (jf.aggregate_runs, jf.analyze_junit_runs):
        for bad in ([], [P] * (jf.MAX_RUNS + 1)):
            with pytest.raises(ValueError):
                function(bad)
        for wrong in (None, P, iter([])):
            with pytest.raises(TypeError):
                function(wrong)


@pytest.mark.parametrize(
    "function, argument",
    [
        (jf.parse_junit_run, None),
        (jf.parse_junit_run, bytearray(b"<testsuite/>")),
        (jf.analyze_junit_runs, [1]),
        (jf.aggregate_runs, [None]),
        (jf.aggregate_runs, [["x"]]),
        (jf.render_json, {}),
        (jf.render_markdown, None),
    ],
)
def test_wrong_types(function, argument):
    with pytest.raises(TypeError):
        function(argument)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"classname": None}, TypeError),
        ({"name": 1}, TypeError),
        ({"name": " "}, ValueError),
        ({"outcome": "ok"}, ValueError),
        ({"duration": 1.0}, TypeError),
        ({"duration": Decimal("NaN")}, ValueError),
        ({"duration": Decimal("-1")}, ValueError),
        ({"retried": 1}, TypeError),
        ({"outcome": jf.SKIPPED, "retried": True}, ValueError),
    ],
)
def test_case_result_validation(kwargs, error):
    values = {"classname": "", "name": "t", "outcome": jf.PASSED, **kwargs}
    with pytest.raises(error):
        jf.CaseResult(**values)


def test_history_and_report_validation():
    a = jf.CaseResult("c", "a", jf.PASSED)
    b = jf.CaseResult("c", "b", jf.PASSED)
    history = jf.CaseHistory((a,))
    for results, error in (([a], TypeError), ((), ValueError), ((a, b), ValueError)):
        with pytest.raises(error):
            jf.CaseHistory(results)
    for count, tests, error in (
        (True, (), TypeError),
        (0, (), ValueError),
        (jf.MAX_RUNS + 1, (), ValueError),
        (1, [history], TypeError),
        (2, (history, history), ValueError),
        (1, (jf.CaseHistory((a, a)),), ValueError),
    ):
        with pytest.raises(error):
            jf.FlakinessReport(count, tests)


def test_ranking_and_exact_output():
    def run(a, b, c, d):
        bodies = {"a": a, "b": b, "c": c, "d": d}
        return suite(*(
            case(name, "<failure/>" if outcome == "F" else "", 'time="1.50"')
            for name, outcome in bodies.items()
        ))

    documents = [run("P", "F", "P", "P"), run("P", "F", "F", "P"), run("P", "F", "P", "F")]
    report = jf.analyze_junit_runs(documents)
    assert [t.name for t in report.ranked] == ["c", "b", "d", "a"]
    rows = json.loads(jf.render_json(report))["tests"]
    assert rows[0] == {
        "rank": 1, "classname": "c", "name": "c", "classification": "flaky",
        "flakiness": "1/1", "failures": 1, "passes": 2, "skips": 0,
        "retried_runs": 0, "pass_rate": "2/3", "duration_p95_seconds": "1.5",
    }
    assert "| 1 | c | c | flaky | 1/1 | 1 | 2/3 | 1.5 |" in jf.render_markdown(report)
    again = jf.analyze_junit_runs(documents)
    assert jf.render_json(again) == jf.render_json(report)
    assert jf.render_markdown(again) == jf.render_markdown(report)


def test_markdown_escapes_names():
    report = jf.aggregate_runs([[jf.CaseResult("<x>", "a|b\nc", jf.PASSED)]])
    assert "| &lt;x&gt; | a\\|b\\nc |" in jf.render_markdown(report)
