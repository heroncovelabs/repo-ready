"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_d24e1_376 as jf


def suite(*cases: str, name: str = "s") -> str:
    return f'<testsuite name="{name}">{"".join(cases)}</testsuite>'


def case(name: str, child: str = "", attrs: str = 'classname="C"') -> str:
    return f'<testcase {attrs} name="{name}">{child}</testcase>'


FAIL = "<failure/>"
SKIP = "<skipped/>"


def _transition_runs() -> list[str]:
    return [
        suite(case("a"), case("b", FAIL), case("c"), case("d")),
        suite(case("a"), case("b", FAIL), case("c", FAIL), case("d")),
        suite(case("a"), case("b", FAIL), case("c"), case("d", FAIL)),
    ]


def test_multi_run_classification_and_ranking() -> None:
    ranked = jf.classify_runs(_transition_runs()).ranked
    assert [(t.name, t.classification) for t in ranked] == [
        ("c", "flaky"),
        ("b", "stable_fail"),
        ("d", "newly_regressed"),
        ("a", "stable_pass"),
    ]
    assert [t.pass_rate for t in ranked] == [
        Fraction(2, 3),
        Fraction(0),
        Fraction(2, 3),
        Fraction(1),
    ]
    assert ranked[0].flakiness == 1


@pytest.mark.parametrize(
    ("history", "expected", "score"),
    [
        (("passed",), "stable_pass", Fraction(0)),
        (("failed",), "stable_fail", Fraction(0)),
        (("passed", "failed"), "newly_regressed", Fraction(0)),
        (("passed", "failed", "skipped", "failed"), "newly_regressed", Fraction(0)),
        (("failed", "passed"), "flaky", Fraction(1)),
        (("passed", "failed", "passed", "passed"), "flaky", Fraction(2, 3)),
        (("flaky",), "flaky", Fraction(1)),
        (("skipped", "absent"), None, Fraction(0)),
    ],
)
def test_history_rules(history, expected, score) -> None:
    test = jf.TestTriage("C", "t", history)
    assert test.classification == expected
    assert test.flakiness == score


def test_skipped_and_absent_runs() -> None:
    report = jf.classify_runs(
        [
            suite(case("t"), case("never", SKIP)),
            suite(case("t", SKIP, 'classname="C" time="9"')),
            suite(),
        ]
    )
    (test,) = report.ranked
    assert test.history == ("passed", "skipped", "absent")
    assert test.pass_rate == 1
    assert test.duration_p95 is None
    assert [t.name for t in report.never_executed] == ["never"]
    assert "## Never executed" in jf.render_markdown(report)
    assert json.loads(jf.render_json(report))["skipped_tests"][0]["name"] == "never"


@pytest.mark.parametrize(
    "document",
    ["<testsuites/>", "<testsuite/>", "<testsuites><testsuite/></testsuites>"],
)
def test_empty_suites(document: str) -> None:
    report = jf.classify_runs([document])
    assert report.tests == ()
    assert "No executed tests." in jf.render_markdown(report)
    assert json.loads(jf.render_json(report))["tests"] == []


XXE = '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]><testsuite/>'


@pytest.mark.parametrize(
    "document",
    [
        XXE,
        "\ufeff" + XXE,
        '<?xml version="1.0"?><!-- c --><?pi?>\n' + XXE,
        XXE.encode("utf-8"),
        XXE.encode("utf-16"),
        XXE.encode("utf-16-le"),
        XXE.encode("utf-32-be"),
        '<!ENTITY x "y"><testsuite/>',
        "<!DOCTYPE testsuite><testsuite/>",
    ],
)
def test_declarations_rejected(document) -> None:
    with pytest.raises(jf.JUnitParseError, match="not allowed"):
        jf.parse_junit_report(document)


def test_doctype_text_inside_cdata_is_allowed() -> None:
    out = "<system-out><![CDATA[<!DOCTYPE html>]]></system-out>"
    assert len(jf.parse_junit_report(suite(case("t", out)))) == 1


@pytest.mark.parametrize(
    "document",
    [
        "",
        "  \n",
        b"",
        "<testsuite>",
        "<!-- open",
        "<html/>",
        "<testsuites><testcase name='t'/></testsuites>",
        "<testsuite><properties><testsuite/></properties></testsuite>",
        suite("<testcase/>"),
        suite(case(" ")),
        suite(case("\ud800")),
        b"\xff<testsuite/>",
        b'<?xml version="1.0" encoding="nope"?><testsuite/>',
    ],
)
def test_malformed_documents(document) -> None:
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_report(document)


@pytest.mark.parametrize(
    "document",
    [
        suite(case("é")).encode("utf-8-sig"),
        suite(case("é")).encode("utf-16"),
        ('<?xml version="1.0" encoding="latin-1"?>' + suite(case("é"))).encode(
            "latin-1"
        ),
        '<a:testsuite xmlns:a="u"><a:testcase name="é"/></a:testsuite>',
    ],
)
def test_encodings_and_namespaces(document) -> None:
    assert [r.name for r in jf.parse_junit_report(document)] == ["é"]


@pytest.mark.parametrize(
    ("child", "attrs", "outcome"),
    [
        ("<error/>", "", "failed"),
        ("<flakyFailure/>", "", "flaky"),
        ("<flakyError/>", "", "flaky"),
        ("<rerunFailure/>", "", "failed"),
        ("<failure/><rerunError/>", "", "failed"),
        ("", 'status="notrun"', "skipped"),
        ("", 'result="suppressed"', "skipped"),
        ("", 'status="run"', "passed"),
    ],
)
def test_outcomes(child: str, attrs: str, outcome: str) -> None:
    (result,) = jf.parse_junit_report(suite(case("t", child, attrs)))
    assert (result.classname, result.outcome) == ("s", outcome)


def test_suite_failure_nesting_and_repeats() -> None:
    nested = f"<testsuites>{suite('<error/>', suite(case('t'), case('t', FAIL)))}</testsuites>"
    report = jf.classify_runs([nested])
    assert [(t.name, t.history) for t in report.ranked] == [
        ("t", ("flaky",)),
        (jf.SUITE_FAILURE_NAME, ("failed",)),
    ]


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count: int, expected: int) -> None:
    cases = [case("t", attrs=f'time="{i}"') for i in range(count, 0, -1)]
    (test,) = jf.classify_runs([suite(*cases)]).ranked
    assert test.duration_p95 == expected


@pytest.mark.parametrize(
    ("raw", "text"),
    [
        ("0", "0"),
        ("0E-99", "0"),
        ("1,234.500", "1234.5"),
        ("1.5e-3", "0.0015"),
        ("1000000000", "1000000000"),
        ("1e-30", "0." + "0" * 29 + "1"),
        ("1" + " " * 3, "1"),
        ("0." + "0" * 62, "0"),
    ],
)
def test_valid_durations(raw: str, text: str) -> None:
    report = jf.classify_runs([suite(case("t", attrs=f'time="{raw}"'))])
    row = json.loads(jf.render_json(report))["tests"][0]
    assert row["duration_p95_seconds"] == text


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "-1",
        "NaN",
        "inf",
        "1,5",
        "1_0",
        "1000000000.1",
        "1e-31",
        "1e999999999999999999999",
        "0." + "0" * 63,
    ],
)
def test_invalid_durations(raw: str) -> None:
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_report(suite(case("t", attrs=f'time="{raw}"')))


@pytest.mark.parametrize("runs", ["<testsuite/>", None, {"<testsuite/>"}, [1]])
def test_classify_runs_types(runs) -> None:
    with pytest.raises(TypeError):
        jf.classify_runs(runs)


def test_classify_runs_errors() -> None:
    with pytest.raises(ValueError, match="empty"):
        jf.classify_runs([])
    with pytest.raises(jf.JUnitParseError, match="run 1"):
        jf.classify_runs(["<testsuite/>", ""])
    with pytest.raises(TypeError):
        jf.parse_junit_report(bytearray(b"<testsuite/>"))


@pytest.mark.parametrize("render", [jf.render_json, jf.render_markdown])
def test_render_type_error(render) -> None:
    with pytest.raises(TypeError):
        render(None)


@pytest.mark.parametrize(
    ("factory", "error"),
    [
        (lambda: jf.CaseResult(None, "t", "passed"), TypeError),
        (lambda: jf.CaseResult("", " ", "passed"), ValueError),
        (lambda: jf.CaseResult("", "t", 1), TypeError),
        (lambda: jf.CaseResult("", "t", "absent"), ValueError),
        (lambda: jf.CaseResult("", "t", "passed", 1.0), TypeError),
        (lambda: jf.CaseResult("", "t", "passed", Decimal("-1")), ValueError),
        (lambda: jf.TestTriage("", "t", ["passed"]), TypeError),
        (lambda: jf.TestTriage("", "t", ()), ValueError),
        (lambda: jf.TestTriage("", "t", ("absent",)), ValueError),
        (lambda: jf.TestTriage("", "t", ("bad",)), ValueError),
        (lambda: jf.TestTriage("", "t", ("skipped",), Decimal(1)), ValueError),
        (lambda: jf.TriageReport(True, ()), TypeError),
        (lambda: jf.TriageReport(0, ()), ValueError),
        (lambda: jf.TriageReport(1, []), TypeError),
        (
            lambda: jf.TriageReport(2, (jf.TestTriage("", "t", ("passed",)),)),
            ValueError,
        ),
        (
            lambda: jf.TriageReport(1, (jf.TestTriage("", "t", ("passed",)),) * 2),
            ValueError,
        ),
    ],
)
def test_constructor_validation(factory, error) -> None:
    with pytest.raises(error):
        factory()


def test_output_is_deterministic_and_escaped() -> None:
    first = suite(case("b"), case("a|&lt;x&gt;&#10;"))
    second = suite(case("a|&lt;x&gt;&#10;"), case("b"))
    one, two = jf.classify_runs([first]), jf.classify_runs([second])
    assert jf.render_json(one) == jf.render_json(two)
    markdown = jf.render_markdown(one)
    assert markdown == jf.render_markdown(two)
    assert "| 1 | C | a\\|&lt;x&gt;\\\\n | stable_pass | 0/1 | 0 | 1/1 | - |" in markdown
