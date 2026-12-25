"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_d25o1_099 as jf


def case(name="t", child="", time=None, classname="c", extra=""):
    time_attr = "" if time is None else f' time="{time}"'
    body = f"<{child}/>" if child else ""
    return (
        f'<testcase classname="{classname}" name="{name}"{time_attr}{extra}>'
        f"{body}</testcase>"
    )


def suite(*cases):
    return "<testsuite>" + "".join(cases) + "</testsuite>"


P = suite(case())
F = suite(case(child="failure"))
S = suite(case(child="skipped"))
X = suite(case(child="flakyFailure"))
EMPTY = "<testsuites/>"


def only(*runs):
    (test,) = jf.aggregate_runs(list(runs)).tests
    return test


@pytest.mark.parametrize(
    ("runs", "expected", "flakiness", "failures"),
    [
        ((P, P), jf.STABLE_PASS, 0, 0),
        ((F, F), jf.STABLE_FAIL, 0, 2),
        ((F,), jf.STABLE_FAIL, 0, 1),
        ((P, F), jf.NEWLY_REGRESSED, 0, 1),
        ((P, P, F, S, F), jf.NEWLY_REGRESSED, 0, 2),
        ((F, P), jf.FLAKY, 1, 1),
        ((P, F, P), jf.FLAKY, 2, 1),
        ((X,), jf.FLAKY, 1, 1),
        ((P, X), jf.FLAKY, 2, 1),
        ((P, S, EMPTY), jf.STABLE_PASS, 0, 0),
    ],
)
def test_transitions(runs, expected, flakiness, failures):
    test = only(*runs)
    assert test.classification == expected
    assert test.flakiness == flakiness
    assert test.failure_count == failures


def test_history_and_exact_pass_rate():
    test = only(P, S, EMPTY, F, P)
    assert test.history == ("passed", "skipped", "absent", "failed", "passed")
    assert test.pass_rate == Fraction(2, 3)
    assert test.skipped_runs == 1


def test_duplicate_entries_within_run():
    assert only(suite(case(), case(child="error"))).history == ("flaky",)
    assert only(suite(case(child="skipped"), case())).history == ("passed",)


@pytest.mark.parametrize(
    ("child", "extra", "outcome"),
    [
        ("error", "", jf.FAILED),
        ("rerunError", "", jf.FAILED),
        ("flakyError", "", jf.FLAKY_RUN),
        ("", ' status="notrun"', jf.SKIPPED),
        ("", ' status="run"', jf.PASSED),
        ("system-out", "", jf.PASSED),
    ],
)
def test_outcome_forms(child, extra, outcome):
    (result,) = jf.parse_junit_xml(suite(case(child=child, extra=extra)))
    assert result.outcome == outcome


def test_nesting_namespaces_bom_and_order():
    text = (
        '\ufeff<?xml version="1.0" encoding="UTF-8"?><!-- c -->'
        '<testsuites xmlns="urn:x"><testsuite><testsuite>'
        '<testcase name="b"/></testsuite><testcase name="a"/></testsuite>'
        '<testcase name="z"/></testsuites>'
    )
    assert [c.name for c in jf.parse_junit_xml(text)] == ["b", "a", "z"]


@pytest.mark.parametrize(
    "text", [EMPTY, "<testsuite/>", "<testsuites><testsuite/></testsuites>"]
)
def test_empty_suites(text):
    assert jf.parse_junit_xml(text) == ()
    report = jf.aggregate_runs([text])
    assert report.tests == ()
    assert "No executed tests." in jf.to_markdown(report)
    assert json.loads(jf.to_json(report))["tests"] == []


def test_skipped_only_is_unclassified():
    report = jf.aggregate_runs([S, S])
    test = report.tests[0]
    assert (test.classification, test.pass_rate, test.duration_p95) == (
        None,
        None,
        None,
    )
    assert report.ranked == ()
    assert "## Never executed\n\n- c::t\n" in jf.to_markdown(report)
    assert json.loads(jf.to_json(report))["never_executed"][0]["name"] == "t"


@pytest.mark.parametrize(
    "text",
    [
        '<!DOCTYPE testsuite [<!ENTITY a "b">]><testsuite>&a;</testsuite>',
        '<?xml version="1.0"?>\n<!-- x --> <!DOCTYPE testsuite><testsuite/>',
        '\ufeff<!DOCTYPE testsuite SYSTEM "file:///etc/passwd"><testsuite/>',
        '<!ENTITY a "b"><testsuite/>',
        '<testsuite><!ENTITY a "b"></testsuite>',
        "<testsuite><!DOCTYPE x></testsuite>",
    ],
)
def test_declarations_rejected(text):
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_xml(text)


@pytest.mark.parametrize("boms", [2, 3])
@pytest.mark.parametrize(
    "body",
    [
        '<!DOCTYPE testsuite [<!ENTITY a "b">]><testsuite>&a;</testsuite>',
        "<testsuite/>",
    ],
)
def test_repeated_boms_rejected(boms, body):
    with pytest.raises(jf.JUnitParseError, match="byte-order mark"):
        jf.parse_junit_xml("\ufeff" * boms + body)


def test_declaration_text_in_cdata_is_allowed():
    text = suite(
        '<testcase name="t"><system-out><![CDATA[<!DOCTYPE html>]]>'
        "</system-out></testcase>"
    )
    assert len(jf.parse_junit_xml(text)) == 1


@pytest.mark.parametrize(
    "text",
    [
        "",
        "  \n",
        "<testsuite>",
        "<!-- open",
        "<html/>",
        "<testsuite>\ud800</testsuite>",
        "<testsuite><testcase/></testsuite>",
        suite(case(name="  ")),
    ],
)
def test_invalid_documents(text):
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_xml(text)


@pytest.mark.parametrize("value", [None, b"<testsuite/>", 1])
def test_parse_type_error(value):
    with pytest.raises(TypeError):
        jf.parse_junit_xml(value)


def test_document_size_limit():
    base = "<testsuite/>"
    padded = base + " " * (jf.MAX_DOCUMENT_CHARS - len(base))
    assert jf.parse_junit_xml(padded) == ()
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_xml(padded + " ")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0", "0"),
        (".5", "0.5"),
        ("2.", "2"),
        ("1,234.50", "1234.50"),
        ("1.5e2", "150"),
        ("1000000000", "1000000000"),
        ("0" * jf.MAX_TIME_CHARS, "0"),
    ],
)
def test_valid_times(raw, expected):
    (result,) = jf.parse_junit_xml(suite(case(time=raw)))
    assert result.duration == Decimal(expected)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "-1",
        "nan",
        "inf",
        "1,23",
        "abc",
        "1e9999",
        "1000000000.1",
        "0" * (jf.MAX_TIME_CHARS + 1),
    ],
)
def test_invalid_times(raw):
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_xml(suite(case(time=raw)))


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case(time=i)) for i in range(count, 0, -1)]
    assert only(*runs).duration_p95 == expected


def test_skipped_time_ignored_for_p95():
    assert only(suite(case(child="skipped", time=9)), P).duration_p95 is None


@pytest.mark.parametrize("value", [P, None, {P}, iter([P]), [P, b"x"]])
def test_aggregate_type_errors(value):
    with pytest.raises(TypeError):
        jf.aggregate_runs(value)


def test_run_count_limits():
    assert jf.aggregate_runs((EMPTY,) * jf.MAX_RUNS).run_count == jf.MAX_RUNS
    for runs in ([], [EMPTY] * (jf.MAX_RUNS + 1)):
        with pytest.raises(ValueError):
            jf.aggregate_runs(runs)


def test_bad_run_reports_index():
    with pytest.raises(jf.JUnitParseError, match="run 1"):
        jf.aggregate_runs([P, ""])


def test_ranking_json_and_markdown():
    def run(a, b, c, d):
        return suite(
            case("a", a, time="1.50"), case("b", b), case("c", c), case("d", d)
        )

    report = jf.aggregate_runs(
        [run("", "failure", "", ""), run("", "failure", "failure", "failure")]
        + [run("", "failure", "failure", "")]
    )
    assert [t.name for t in report.ranked] == ["d", "b", "c", "a"]
    data = json.loads(jf.to_json(report))
    assert [t["name"] for t in data["tests"]] == ["d", "b", "c", "a"]
    assert data["tests"][0]["pass_rate"] == "2/3"
    assert data["tests"][3]["pass_rate"] == "1/1"
    assert data["tests"][3]["duration_p95_seconds"] == "1.5"
    assert jf.to_json(report).endswith("}\n")
    lines = jf.to_markdown(report).splitlines()
    assert lines[6] == "| 1 | c::d | flaky | 2 | 1 | 2/3 | - |"
    assert lines[9] == "| 4 | c::a | stable_pass | 0 | 0 | 1/1 | 1.5 |"


def test_output_is_independent_of_case_order():
    first = jf.aggregate_runs([suite(case("a"), case("b"))])
    second = jf.aggregate_runs([suite(case("b"), case("a"))])
    assert jf.to_json(first) == jf.to_json(second)
    assert jf.to_markdown(first) == jf.to_markdown(second)


def test_markdown_escaping():
    report = jf.aggregate_runs([suite(case("x|y&#10;&lt;z_", classname=""))])
    assert "| x\\|y &lt;z\\_ |" in jf.to_markdown(report)


@pytest.mark.parametrize("function", [jf.to_json, jf.to_markdown])
def test_render_type_error(function):
    with pytest.raises(TypeError):
        function({})


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((1, "t", jf.PASSED, None), TypeError),
        (("c", "", jf.PASSED, None), ValueError),
        (("c", "t", 1, None), TypeError),
        (("c", "t", "other", None), ValueError),
        (("c", "t", jf.PASSED, 1.0), TypeError),
        (("c", "t", jf.PASSED, Decimal(-1)), ValueError),
        (("c", "t", jf.PASSED, Decimal("NaN")), ValueError),
    ],
)
def test_case_result_validation(args, error):
    with pytest.raises(error):
        jf.CaseResult(*args)


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (("c", None, ("passed",), ()), TypeError),
        (("c", " t", ("passed",), ()), ValueError),
        (("c", "t", ["passed"], ()), TypeError),
        (("c", "t", (), ()), ValueError),
        (("c", "t", ("absent",), ()), ValueError),
        (("c", "t", ("bad",), ()), ValueError),
        (("c", "t", ("passed",), []), TypeError),
        (("c", "t", ("passed",), (1,)), TypeError),
    ],
)
def test_test_triage_validation(args, error):
    with pytest.raises(error):
        jf.TestTriage(*args)


def test_triage_report_validation():
    test = jf.TestTriage("c", "t", ("passed",), ())
    for args, error in [
        ((True, ()), TypeError),
        ((0, ()), ValueError),
        ((jf.MAX_RUNS + 1, ()), ValueError),
        ((1, [test]), TypeError),
        ((2, (test,)), ValueError),
        ((1, (test, test)), ValueError),
    ]:
        with pytest.raises(error):
            jf.TriageReport(*args)
