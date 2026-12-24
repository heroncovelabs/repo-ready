"""Tests for the multi-run JUnit flakiness classifier."""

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
    "R": "<flakyFailure/>",
}


def case(code: str, name: str = "t", time: str | None = None) -> str:
    attr = "" if time is None else f' time="{time}"'
    return f'<testcase classname="c" name="{name}"{attr}>{BODIES[code]}</testcase>'


def suite(*cases: str) -> str:
    return f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>"


def history(codes: str) -> jf.TestHistory:
    """Aggregate one test; ``-`` means absent from that run."""
    runs = [suite() if c == "-" else suite(case(c)) for c in codes]
    return jf.aggregate_runs(runs).tests[0]


@pytest.mark.parametrize(
    ("codes", "label", "rate", "flakiness"),
    [
        ("P", "stable_pass", Fraction(1), Fraction(0)),
        ("PPP", "stable_pass", Fraction(1), Fraction(0)),
        ("F", "stable_fail", Fraction(0), Fraction(0)),
        ("FE", "stable_fail", Fraction(0), Fraction(0)),
        ("PF", "newly_regressed", Fraction(1, 2), Fraction(1)),
        ("PPFF", "newly_regressed", Fraction(1, 2), Fraction(1, 3)),
        ("PSF-", "newly_regressed", Fraction(1, 2), Fraction(1)),
        ("FP", "flaky", Fraction(1, 2), Fraction(1)),
        ("PFP", "flaky", Fraction(2, 3), Fraction(1)),
        ("PFPP", "flaky", Fraction(3, 4), Fraction(2, 3)),
        ("R", "flaky", Fraction(0), Fraction(1)),
        ("PR", "flaky", Fraction(1, 2), Fraction(1)),
        ("SS", None, None, Fraction(0)),
        ("SP", "stable_pass", Fraction(1), Fraction(0)),
    ],
)
def test_transitions(codes, label, rate, flakiness):
    result = history(codes)
    assert result.classification == label
    assert result.pass_rate == rate
    assert result.flakiness == flakiness


def test_counts_and_absent_runs():
    result = history("P-SFR")
    assert result.outcomes == ("passed", None, "skipped", "failed", "flaky")
    assert (result.passes, result.failures, result.skips) == (1, 2, 1)


def test_duplicates_within_a_run_are_merged():
    report = jf.aggregate_runs([suite(case("P"), case("F"))])
    assert report.tests[0].outcomes == ("flaky",)
    report = jf.aggregate_runs([suite(case("S"), case("F"))])
    assert report.tests[0].outcomes == ("failed",)


def test_empty_suites():
    for xml in ("<testsuites/>", "<testsuite/>", suite()):
        assert jf.parse_junit_run(xml) == ()
    report = jf.aggregate_runs(["<testsuite/>"])
    assert report == jf.FlakinessReport(1, ())
    assert json.loads(jf.render_json(report)) == {"run_count": 1, "tests": []}
    assert jf.render_markdown(report).count("\n") == 2


def test_parse_shapes():
    xml = (
        '\ufeff<?xml version="1.0"?><!-- c --><j:testsuite xmlns:j="u">'
        '<j:testsuite><j:testcase name=" a " status="notrun"/></j:testsuite>'
        '<j:testcase name="b"><j:flakyError/></j:testcase>'
        "<j:testcase name='d'><system-out><![CDATA[<!DOCTYPE html>]]>"
        "</system-out></j:testcase></j:testsuite>"
    )
    found = {c.identifier: c.status for c in jf.parse_junit_run(xml)}
    assert found == {"a": "skipped", "b": "flaky", "d": "passed"}


@pytest.mark.parametrize(
    "prolog",
    [
        "<!DOCTYPE testsuite>",
        '<!DOCTYPE testsuite [<!ENTITY a "b">]>',
        '<?xml version="1.0"?>\n<!-- x -->\n<!DOCTYPE testsuite SYSTEM "f">',
        '\ufeff<!ENTITY a "b">',
    ],
)
def test_dtd_rejected(prolog):
    with pytest.raises(ValueError, match="DOCTYPE"):
        jf.parse_junit_run(prolog + "<testsuite/>")


@pytest.mark.parametrize("boms", ["\ufeff\ufeff", "\ufeff\ufeff\ufeff"])
def test_repeated_bom_cannot_hide_a_dtd(boms):
    xml = (
        '<!DOCTYPE testsuite [<!ENTITY a "b">]>'
        '<testsuite><testcase name="&a;"/></testsuite>'
    )
    with pytest.raises(ValueError, match="byte-order mark"):
        jf.parse_junit_run(boms + xml)


def test_parser_rejects_doctype_without_prolog_check(monkeypatch):
    monkeypatch.setattr(jf, "_has_dtd", lambda text: False)
    with pytest.raises(ValueError, match="DOCTYPE"):
        jf.parse_junit_run('<!DOCTYPE testsuite [<!ENTITY a "b">]><testsuite/>')


@pytest.mark.parametrize(
    "xml",
    [
        "",
        "  \n",
        "<testsuite>",
        "<!-- open",
        "<testsuite>\ud800</testsuite>",
        "<testsuite>&nope;</testsuite>",
        "<html/>",
        "<testcase name='a'/>",
        "<testsuites><testcase name='a'/></testsuites>",
        "<testsuite><testcase/></testsuite>",
        "<testsuite><testcase name=' '/></testsuite>",
    ],
)
def test_malformed_xml(xml):
    with pytest.raises(ValueError):
        jf.parse_junit_run(xml)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0", Decimal(0)),
        (" +1.5 ", Decimal("1.5")),
        (".5", Decimal("0.5")),
        ("1,234.5", Decimal("1234.5")),
        ("1e-99", Decimal("1e-99")),
        ("1e9", jf.MAX_DURATION_SECONDS),
        ("1000000000", jf.MAX_DURATION_SECONDS),
        ("0." + "1" * 30, Decimal("0." + "1" * 30)),
    ],
)
def test_accepted_times(text, expected):
    assert jf.parse_junit_run(suite(case("P", time=text)))[0].duration == expected


@pytest.mark.parametrize(
    "text",
    ["", "-1", "nan", "inf", "abc", "1,23", "1e-100", "1000000000.1", "1e10",
     "0." + "1" * 31],
)
def test_rejected_times(text):
    with pytest.raises(ValueError):
        jf.parse_junit_run(suite(case("P", time=text)))


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (19, 19), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case("P", time=str(i))) for i in range(count, 0, -1)]
    assert jf.aggregate_runs(runs).tests[0].duration_p95 == Decimal(expected)


def test_p95_ignores_skipped_and_missing():
    runs = [suite(case("S", time="9")), suite(case("P"))]
    assert jf.aggregate_runs(runs).tests[0].duration_p95 is None


def test_ranking_and_rendering():
    runs = [
        suite(case("P", "z", "1.50"), case("F", "bad"), case("P", "a")),
        suite(case("F", "z"), case("F", "bad"), case("P", "a")),
        suite(case("P", "z"), case("F", "bad"), case("P", "a")),
    ]
    report = jf.aggregate_runs(runs)
    assert [t.identifier for t in report.ranked] == ["c.z", "c.bad", "c.a"]
    data = json.loads(jf.render_json(report))
    assert data["tests"][0] == {
        "test": "c.z",
        "classification": "flaky",
        "flakiness": "1/1",
        "failures": 1,
        "passes": 2,
        "skips": 0,
        "pass_rate": "2/3",
        "duration_p95": "1.50",
        "outcomes": ["passed", "failed", "passed"],
    }
    lines = jf.render_markdown(report).splitlines()
    assert lines[2] == "| 1 | c.z | flaky | 1/1 | 1 | 2/3 | 1.50 |"
    assert lines[3] == "| 2 | c.bad | stable_fail | 0/1 | 3 | 0/1 | - |"
    assert jf.render_json(report) == jf.render_json(jf.aggregate_runs(runs))


def test_identifier_tie_break_and_markdown_escaping():
    xml = suite(case("S", "b"), case("S", "a|&lt;x&gt;&#10;_"))
    lines = jf.render_markdown(jf.aggregate_runs([xml])).splitlines()
    assert lines[2] == r"| 1 | c.a\|&lt;x&gt; \_ | - | 0/1 | 0 | - | - |"
    assert lines[3].startswith("| 2 | c.b |")


@pytest.mark.parametrize("value", [None, "<testsuite/>", b"x", {"a"}, iter([])])
def test_aggregate_type_errors(value):
    with pytest.raises(TypeError):
        jf.aggregate_runs(value)


def test_aggregate_value_and_item_errors():
    with pytest.raises(ValueError):
        jf.aggregate_runs([])
    with pytest.raises(ValueError, match="run 1"):
        jf.aggregate_runs(("<testsuite/>", ""))
    with pytest.raises(TypeError, match="run 0"):
        jf.aggregate_runs([b"<testsuite/>"])


@pytest.mark.parametrize("function", [jf.parse_junit_run, jf.render_json,
                                      jf.render_markdown])
def test_public_function_type_errors(function):
    with pytest.raises(TypeError):
        function(None)


@pytest.mark.parametrize(
    ("factory", "args", "error"),
    [
        (jf.CaseResult, (1, "passed", None), TypeError),
        (jf.CaseResult, (" ", "passed", None), ValueError),
        (jf.CaseResult, ("t", 1, None), TypeError),
        (jf.CaseResult, ("t", "x", None), ValueError),
        (jf.CaseResult, ("t", "passed", 1.0), TypeError),
        (jf.CaseResult, ("t", "passed", Decimal(-1)), ValueError),
        (jf.CaseResult, ("t", "passed", Decimal("NaN")), ValueError),
        (jf.TestHistory, ("", ("passed",), ()), ValueError),
        (jf.TestHistory, ("t", ["passed"], ()), TypeError),
        (jf.TestHistory, ("t", ("passed",), []), TypeError),
        (jf.TestHistory, ("t", (1,), ()), TypeError),
        (jf.TestHistory, ("t", ("x",), ()), ValueError),
        (jf.TestHistory, ("t", (), ()), ValueError),
        (jf.TestHistory, ("t", (None,), ()), ValueError),
        (jf.TestHistory, ("t", ("passed",), (1,)), TypeError),
        (jf.TestHistory, ("t", ("skipped",), (Decimal(1),)), ValueError),
        (jf.FlakinessReport, (True, ()), TypeError),
        (jf.FlakinessReport, (0, ()), ValueError),
        (jf.FlakinessReport, (1, []), TypeError),
        (jf.FlakinessReport, (1, (None,)), TypeError),
    ],
)
def test_model_validation(factory, args, error):
    with pytest.raises(error):
        factory(*args)


def test_report_consistency():
    one = jf.TestHistory("t", ("passed",), ())
    assert jf.FlakinessReport(1, (one,)).ranked == (one,)
    with pytest.raises(ValueError):
        jf.FlakinessReport(2, (one,))
    with pytest.raises(ValueError):
        jf.FlakinessReport(1, (one, one))
