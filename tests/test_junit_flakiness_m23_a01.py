"""Tests for multi-run JUnit flakiness classification."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_m23_a01 as jf

_CHILD = {
    "P": "",
    "F": "<failure/>",
    "E": "<error/>",
    "S": "<skipped/>",
    "X": "<flakyFailure/>",
}


def _case(kind: str, name: str = "t", time: str | None = None) -> str:
    attr = "" if time is None else f' time="{time}"'
    return f'<testcase classname="c" name="{name}"{attr}>{_CHILD[kind]}</testcase>'


def _suite(*cases: str) -> str:
    return "<testsuite>" + "".join(cases) + "</testsuite>"


def _history(kinds: str) -> jf.TestTriage:
    runs = [_suite() if k == "-" else _suite(_case(k)) for k in kinds]
    return jf.classify_runs(runs).tests[0]


@pytest.mark.parametrize(
    ("kinds", "label", "rate", "failures", "score"),
    [
        ("P", jf.STABLE_PASS, Fraction(1), 0, Fraction(0)),
        ("PSP-", jf.STABLE_PASS, Fraction(1), 0, Fraction(0)),
        ("FE", jf.STABLE_FAIL, Fraction(0), 2, Fraction(0)),
        ("PF", jf.NEWLY_REGRESSED, Fraction(1, 2), 1, Fraction(0)),
        ("PPSFF", jf.NEWLY_REGRESSED, Fraction(1, 2), 2, Fraction(0)),
        ("FP", jf.FLAKY, Fraction(1, 2), 1, Fraction(1)),
        ("FPP", jf.FLAKY, Fraction(2, 3), 1, Fraction(1, 2)),
        ("PFP", jf.FLAKY, Fraction(2, 3), 1, Fraction(1)),
        ("X", jf.FLAKY, Fraction(0), 1, Fraction(1)),
        ("PXP", jf.FLAKY, Fraction(2, 3), 1, Fraction(2, 3)),
    ],
)
def test_transitions(kinds, label, rate, failures, score):
    test = _history(kinds)
    assert test.classification == label
    assert test.pass_rate == rate
    assert test.failure_count == failures
    assert test.flakiness == score


def test_skipped_only_and_absent():
    report = jf.classify_runs([_suite(_case("S", time="9")), _suite()])
    test = report.skipped_only[0]
    assert report.ranked == ()
    assert test.outcomes == ("skipped", "absent")
    assert test.classification is None
    assert test.pass_rate is None
    assert test.p95_duration is None
    assert "## Skipped only" in jf.render_markdown(report)
    assert json.loads(jf.render_json(report))["skipped_only"][0]["name"] == "t"


def test_empty_suites():
    report = jf.classify_runs([_suite(), "<testsuites/>"])
    assert report.tests == ()
    assert json.loads(jf.render_json(report)) == {
        "run_count": 2,
        "tests": [],
        "skipped_only": [],
    }
    assert jf.render_markdown(report).endswith("--- |\n")


def test_duplicates_and_shards_merge_within_a_run():
    mixed = jf.classify_runs([[_suite(_case("F")), _suite(_case("P"))]])
    assert mixed.tests[0].outcomes == ("flaky",)
    failed = jf.classify_runs([_suite(_case("S"), _case("F"))])
    assert failed.tests[0].outcomes == ("failed",)
    passed = jf.classify_runs([(_suite(_case("S")), _suite(_case("P")))])
    assert passed.tests[0].outcomes == ("passed",)


@pytest.mark.parametrize(
    ("count", "expected"), [(1, 1), (19, 19), (20, 19), (21, 20), (100, 95)]
)
def test_p95_nearest_rank(count, expected):
    cases = [_case("P", time=str(n)) for n in range(count, 0, -1)]
    report = jf.classify_runs([_suite(*cases)])
    assert report.tests[0].p95_duration == Decimal(expected)


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ("0", "0"),
        ("1.500", "1.5"),
        (".25", "0.25"),
        ("1.0E-4", "0.0001"),
        ("1000000000", "1000000000"),
        ("1e99", None),
        ("1000000000.1", None),
        ("0." + "1" * 30, "0." + "1" * 30),
        ("0." + "1" * 31, None),
        ("1e100", None),
        ("-1", None),
        ("nan", None),
        ("inf", None),
        ("1,000", None),
        ("", None),
    ],
)
def test_time_limits(raw, shown):
    xml = _suite(_case("P", time=raw))
    if shown is None:
        with pytest.raises(ValueError):
            jf.parse_junit_xml(xml)
        return
    payload = json.loads(jf.render_json(jf.classify_runs([xml])))
    assert payload["tests"][0]["p95_duration_seconds"] == shown


@pytest.mark.parametrize(
    "xml",
    [
        '<!DOCTYPE testsuite><testsuite/>',
        '<!DOCTYPE t [<!ENTITY a "aaaa">]><testsuite>&a;</testsuite>',
        '<?xml version="1.0"?><!-- c --><!DOCTYPE t SYSTEM "file:///x"><testsuite/>',
        '<testsuite><!ENTITY a "b"></testsuite>',
    ],
)
@pytest.mark.parametrize("encoding", [None, "utf-8", "utf-16", "utf-16-le", "utf-32"])
def test_rejects_declarations(xml, encoding):
    document = xml if encoding is None else xml.encode(encoding)
    with pytest.raises(ValueError, match="DOCTYPE"):
        jf.parse_junit_xml(document)


def test_declaration_text_in_cdata_and_comments_is_allowed():
    xml = (
        "<testsuite><!-- <!ENTITY> --><testcase name='t'><system-out>"
        "<![CDATA[<!DOCTYPE html>]]></system-out></testcase></testsuite>"
    )
    assert jf.parse_junit_xml(xml)[0].outcome == "passed"


@pytest.mark.parametrize(
    "encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-be", "utf-32-le"]
)
def test_byte_encodings(encoding):
    data = _suite(_case("P", name="é")).encode(encoding)
    assert jf.parse_junit_xml(data)[0].name == "é"


def test_declared_encoding_namespace_and_notrun():
    data = (
        '<?xml version="1.0" encoding="latin-1"?><a:testsuites xmlns:a="u">'
        '<a:testsuite><a:testcase name="é" status="notrun"/></a:testsuite>'
        "</a:testsuites>"
    ).encode("latin-1")
    (case,) = jf.parse_junit_xml(data)
    assert (case.classname, case.name, case.outcome) == ("", "é", "skipped")


@pytest.mark.parametrize(
    "document",
    [
        "",
        "  ",
        b"",
        "<testsuite>",
        "<html/>",
        "<testsuite><testcase/></testsuite>",
        "<testsuite><testcase name=' '/></testsuite>",
        b"<testsuite>\xff</testsuite>",
        b'<?xml version="1.0" encoding="nope"?><testsuite/>',
        "<testsuite name='\ud800'/>",
    ],
)
def test_invalid_documents(document):
    with pytest.raises(ValueError):
        jf.parse_junit_xml(document)


@pytest.mark.parametrize("value", [None, 1, bytearray(b"<testsuite/>")])
def test_wrong_document_type(value):
    with pytest.raises(TypeError):
        jf.parse_junit_xml(value)


@pytest.mark.parametrize(
    ("runs", "error"),
    [
        ("<testsuite/>", TypeError),
        (None, TypeError),
        ([1], TypeError),
        ([[1]], TypeError),
        ([], ValueError),
        ([[]], ValueError),
        ([""], ValueError),
    ],
)
def test_invalid_runs(runs, error):
    with pytest.raises(error):
        jf.classify_runs(runs)


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((1, "n", "passed", None), TypeError),
        (("c", None, "passed", None), TypeError),
        (("c", "", "passed", None), ValueError),
        (("c", "n", 1, None), TypeError),
        (("c", "n", "absent", None), ValueError),
        (("c", "n", "passed", 1.0), TypeError),
        (("c", "n", "passed", Decimal("-1")), ValueError),
        (("c", "n", "passed", Decimal("NaN")), ValueError),
    ],
)
def test_case_result_validation(args, error):
    with pytest.raises(error):
        jf.CaseResult(*args)


@pytest.mark.parametrize(
    ("outcomes", "duration", "error"),
    [
        (["passed"], None, TypeError),
        ((1,), None, TypeError),
        ((), None, ValueError),
        (("absent",), None, ValueError),
        (("odd",), None, ValueError),
        (("skipped",), Decimal(1), ValueError),
    ],
)
def test_triage_validation(outcomes, duration, error):
    with pytest.raises(error):
        jf.TestTriage("c", "n", outcomes, duration)


def test_report_validation():
    test = jf.TestTriage("c", "n", ("passed",), None)
    assert jf.TriageReport(1, (test,)).ranked == (test,)
    for args, error in [
        (("1", ()), TypeError),
        ((True, ()), TypeError),
        ((1, [test]), TypeError),
        ((1, (None,)), TypeError),
        ((0, ()), ValueError),
        ((2, (test,)), ValueError),
        ((1, (test, test)), ValueError),
    ]:
        with pytest.raises(error):
            jf.TriageReport(*args)


@pytest.mark.parametrize("render", [jf.render_json, jf.render_markdown])
def test_renderers_reject_wrong_type(render):
    with pytest.raises(TypeError):
        render({})


def test_ranking_and_output_are_deterministic():
    names = ["stable", "b_fail", "a_fail", "half", "full"]
    kinds = ["PPP", "FFF", "FFF", "FPP", "PFP"]

    def runs(order):
        return [
            _suite(*(_case(kinds[i][r], names[i]) for i in order)) for r in range(3)
        ]

    first = jf.classify_runs(runs(range(5)))
    second = jf.classify_runs(runs([4, 3, 2, 1, 0]))
    assert [t.name for t in first.ranked] == [
        "full",
        "half",
        "a_fail",
        "b_fail",
        "stable",
    ]
    assert jf.render_json(first) == jf.render_json(second)
    assert jf.render_markdown(first) == jf.render_markdown(second)
    assert (
        "| 1 | c | full | flaky | 1/1 | 1 | 2/3 | n/a | PFP |"
        in jf.render_markdown(first)
    )


def test_markdown_escapes_names():
    test = jf.TestTriage("a|b", "x\n<y>_", ("passed",), None)
    text = jf.render_markdown(jf.TriageReport(1, (test,)))
    assert "| a\\|b | x\\\\n&lt;y&gt;\\_ |" in text
