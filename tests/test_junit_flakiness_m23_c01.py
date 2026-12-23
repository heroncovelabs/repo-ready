"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_m23_c01 as jf

_CHILD = {"P": "", "F": "<failure/>", "E": "<error/>", "S": "<skipped/>"}


def _case(name: str, code: str = "P", time: str | None = None) -> str:
    attr = "" if time is None else f' time="{time}"'
    return f'<testcase classname="c" name="{name}"{attr}>{_CHILD[code]}</testcase>'


def _suite(*cases: str) -> str:
    return f"<testsuite>{''.join(cases)}</testsuite>"


def _history(codes: str) -> list[str]:
    """One run per code; ``-`` means the test is absent."""
    return [_suite() if c == "-" else _suite(_case("t", c)) for c in codes]


@pytest.mark.parametrize(
    ("codes", "category", "rate", "flakiness"),
    [
        ("P", jf.STABLE_PASS, Fraction(1), Fraction(0)),
        ("F", jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("FE", jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("PF", jf.NEWLY_REGRESSED, Fraction(1, 2), Fraction(0)),
        ("PPFF", jf.NEWLY_REGRESSED, Fraction(1, 2), Fraction(0)),
        ("PSF-", jf.NEWLY_REGRESSED, Fraction(1, 2), Fraction(0)),
        ("FP", jf.FLAKY, Fraction(1, 2), Fraction(1)),
        ("PFP", jf.FLAKY, Fraction(2, 3), Fraction(1)),
        ("FPPF", jf.FLAKY, Fraction(1, 2), Fraction(2, 3)),
        ("SP-S", jf.STABLE_PASS, Fraction(1), Fraction(0)),
    ],
)
def test_transitions(
    codes: str, category: str, rate: Fraction, flakiness: Fraction
) -> None:
    (test,) = jf.classify_runs(_history(codes)).tests
    assert (test.category, test.pass_rate, test.flakiness) == (category, rate, flakiness)


def test_skipped_only_and_empty_suites() -> None:
    report = jf.classify_runs(_history("S-S"))
    assert report.tests == ()
    assert report.skipped_only == (("c", "t"),)
    assert "## Skipped only" in jf.render_markdown(report)
    empty = jf.classify_runs(["<testsuites/>", "<testsuite/>"])
    assert json.loads(jf.render_json(empty)) == {
        "run_count": 2,
        "tests": [],
        "skipped_only": [],
    }
    assert jf.render_markdown(empty).endswith("---: |\n")


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (19, 19), (20, 19), (21, 20)])
def test_p95_nearest_rank(count: int, expected: int) -> None:
    runs = [_suite(_case("t", time=str(i))) for i in range(count, 0, -1)]
    assert jf.classify_runs(runs).tests[0].duration_p95 == expected


def test_p95_ignores_skipped_and_missing_times() -> None:
    runs = [
        _suite(_case("t", time="2")),
        _suite(_case("t", "S", "99")),
        _suite(_case("t")),
    ]
    assert jf.classify_runs(runs).tests[0].duration_p95 == 2.0
    assert jf.classify_runs(_history("P")).tests[0].duration_p95 is None


@pytest.mark.parametrize(
    ("value", "seconds"),
    [("0", 0.0), (".5", 0.5), ("1.", 1.0), ("1e2", 100.0), ("1,234.5", 1234.5)],
)
def test_valid_times(value: str, seconds: float) -> None:
    assert jf.parse_junit_xml(_suite(_case("t", time=value)))[0].duration == seconds


@pytest.mark.parametrize("value", ["", "-1", "nan", "inf", "1e999", "1_0", "1,23", "x"])
def test_invalid_times(value: str) -> None:
    with pytest.raises(jf.JUnitError, match="time"):
        jf.parse_junit_xml(_suite(_case("t", time=value)))


def test_nesting_namespaces_suite_fallback_and_notrun() -> None:
    xml = (
        '<testsuites xmlns="urn:x"><testsuite name="outer"><testsuite name="inner">'
        '<testcase name="b" status="notrun"/></testsuite>'
        '<testcase name="a"/></testsuite></testsuites>'
    )
    assert [(c.classname, c.name, c.outcome) for c in jf.parse_junit_xml(xml)] == [
        ("inner", "b", jf.SKIPPED),
        ("outer", "a", jf.PASSED),
    ]


def test_duplicates_keep_worst_outcome_and_longest_time() -> None:
    xml = _suite(_case("t", "F", "1"), _case("t", "P", "3"), _case("t", "S"))
    assert jf.parse_junit_xml(xml) == (jf.CaseResult("c", "t", jf.FAILED, 3.0),)


@pytest.mark.parametrize(
    "document",
    [
        '<!DOCTYPE testsuite [<!ENTITY a "b">]><testsuite>&a;</testsuite>',
        '\ufeff<?xml version="1.0"?>\n<!-- x --><!DOCTYPE testsuite><testsuite/>',
        '<!ENTITY a "b"><testsuite/>',
        "<!DOCTYPE testsuite><testsuite/>".encode("utf-16"),
        "<!DOCTYPE testsuite><testsuite/>".encode("utf-16-le"),
        "<!DOCTYPE testsuite><testsuite/>".encode("utf-16-be"),
    ],
)
def test_doctype_and_entity_rejected(document: str | bytes) -> None:
    with pytest.raises(jf.UnsafeXMLError):
        jf.parse_junit_xml(document)
    with pytest.raises(jf.UnsafeXMLError, match="run 1"):
        jf.classify_runs(["<testsuite/>", document])


def test_doctype_text_in_cdata_and_comment_is_allowed() -> None:
    xml = (
        "<!-- <!DOCTYPE x> --><testsuite><system-out>"
        "<![CDATA[<!DOCTYPE html>]]></system-out></testsuite>"
    )
    assert jf.parse_junit_xml(xml) == ()


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "latin-1"])
def test_byte_encodings(encoding: str) -> None:
    declared = "utf-8" if encoding == "utf-8-sig" else encoding
    xml = f'<?xml version="1.0" encoding="{declared}"?>' + _suite(_case("é"))
    assert jf.parse_junit_xml(xml.encode(encoding))[0].name == "é"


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
        "<testsuite><testcase/></testsuite>",
        "<testsuite><testcase name=' '/></testsuite>",
        "<testsuite name='\ud800'/>",
        b"<testsuite name='\xff'/>",
        b"<?xml version='1.0' encoding='nope'?><testsuite/>",
    ],
)
def test_malformed_documents(document: str | bytes) -> None:
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_xml(document)


@pytest.mark.parametrize("value", [None, 1, bytearray(b"<testsuite/>")])
def test_parse_type_errors(value: object) -> None:
    with pytest.raises(TypeError):
        jf.parse_junit_xml(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [None, "<testsuite/>", {"<testsuite/>"}, [1]])
def test_classify_type_errors(value: object) -> None:
    with pytest.raises(TypeError):
        jf.classify_runs(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [[], ()])
def test_classify_empty_runs(value: list[str]) -> None:
    with pytest.raises(ValueError):
        jf.classify_runs(value)


@pytest.mark.parametrize("render", [jf.render_json, jf.render_markdown])
def test_render_type_error(render) -> None:
    with pytest.raises(TypeError):
        render({})


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((1, "t", ("passed",), None), TypeError),
        (("c", " ", ("passed",), None), ValueError),
        (("c", "t", ["passed"], None), TypeError),
        (("c", "t", (1,), None), TypeError),
        (("c", "t", ("odd",), None), ValueError),
        (("c", "t", (), None), ValueError),
        (("c", "t", ("skipped",), None), ValueError),
        (("c", "t", ("passed",), "1"), TypeError),
        (("c", "t", ("passed",), True), TypeError),
        (("c", "t", ("passed",), -0.1), ValueError),
        (("c", "t", ("passed",), float("nan")), ValueError),
    ],
)
def test_triage_validation(args: tuple, error: type[Exception]) -> None:
    with pytest.raises(error):
        jf.TestTriage(*args)


_OK = jf.TestTriage("c", "t", (jf.PASSED,), 0.0)


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((True, (), ()), TypeError),
        ((0, (), ()), ValueError),
        ((1, [], ()), TypeError),
        ((1, (None,), ()), TypeError),
        ((2, (_OK,), ()), ValueError),
        ((1, (), ("ab",)), TypeError),
        ((1, (), (("c", ""),)), ValueError),
        ((1, (_OK,), (("c", "t"),)), ValueError),
    ],
)
def test_report_validation(args: tuple, error: type[Exception]) -> None:
    with pytest.raises(error):
        jf.TriageReport(*args)


def test_ranked_output_is_deterministic() -> None:
    codes = {"z_ok": "PPP", "b_fail": "FFF", "a_reg": "PFF", "flaky": "PFP"}
    runs = [
        _suite(*(_case(n, c[i]) for n, c in codes.items())) for i in range(3)
    ]
    reordered = [
        _suite(*(_case(n, c[i]) for n, c in reversed(codes.items()))) for i in range(3)
    ]
    report = jf.classify_runs(runs)
    rows = json.loads(jf.render_json(report))["tests"]
    assert [r["name"] for r in rows] == ["flaky", "b_fail", "a_reg", "z_ok"]
    assert rows[0]["pass_rate"] == "2/3"
    assert rows[0]["flakiness"] == "1/1"
    assert jf.render_json(report) == jf.render_json(jf.classify_runs(reordered))
    markdown = jf.render_markdown(report)
    assert markdown == jf.render_markdown(jf.classify_runs(reordered))
    assert "| 1 | c | flaky | flaky | 1/1 | 1 | 2/3 | - |" in markdown


def test_markdown_escapes_names() -> None:
    report = jf.classify_runs([_suite(_case("a|b&#10;&lt;i>"))])
    assert "a\\|b &lt;i&gt;" in jf.render_markdown(report)
