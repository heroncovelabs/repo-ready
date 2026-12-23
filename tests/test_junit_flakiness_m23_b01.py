"""Tests for repo_ready.junit_flakiness_m23_b01."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_m23_b01 as jf

_CHILD = {"P": "", "F": "<failure/>", "E": "<error/>", "S": "<skipped/>"}


def case(name: str, code: str = "P", time: str | None = None, cls: str = "c") -> str:
    attr = "" if time is None else f' time="{time}"'
    return f'<testcase classname="{cls}" name="{name}"{attr}>{_CHILD[code]}</testcase>'


def suite(*cases: str) -> str:
    return f"<testsuite>{''.join(cases)}</testsuite>"


def history(codes: str) -> jf.TestTriage:
    """Analyze one test over runs; ``-`` means absent."""
    runs = [suite() if c == "-" else suite(case("t", c)) for c in codes]
    return jf.analyze_runs(runs).tests[0]


@pytest.mark.parametrize(
    ("codes", "expected", "rate", "flakiness"),
    [
        ("P", jf.STABLE_PASS, Fraction(1), Fraction(0)),
        ("PSP", jf.STABLE_PASS, Fraction(1), Fraction(0)),
        ("F", jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("FSE", jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("PF", jf.NEWLY_REGRESSED, Fraction(1, 2), Fraction(0)),
        ("PPSF-F", jf.NEWLY_REGRESSED, Fraction(1, 2), Fraction(0)),
        ("FP", jf.FLAKY, Fraction(1, 2), Fraction(1)),
        ("FFPP", jf.FLAKY, Fraction(1, 2), Fraction(1, 3)),
        ("PFFP", jf.FLAKY, Fraction(1, 2), Fraction(2, 3)),
        ("PFP", jf.FLAKY, Fraction(2, 3), Fraction(1)),
    ],
)
def test_transitions(codes, expected, rate, flakiness):
    test = history(codes)
    assert test.classification == expected
    assert test.pass_rate == rate
    assert test.flakiness == flakiness


def test_skip_and_absence_counts():
    test = history("P-SF")
    assert test.outcomes == ("passed", None, "skipped", "failed")
    assert (test.pass_count, test.failure_count, test.skip_count) == (1, 1, 1)


def test_skipped_only_and_notrun():
    notrun = '<testcase name="d" status="notrun"/>'
    report = jf.analyze_runs([suite(case("s", "S", "1"), notrun)] * 2)
    assert report.tests == ()
    assert report.skipped_only == (("", "d"), ("c", "s"))
    assert "## Never executed" in jf.render_markdown(report)


@pytest.mark.parametrize(
    "document",
    ["<testsuite/>", "<testsuites/>", "<testsuites><testsuite/></testsuites>"],
)
def test_empty_suites(document):
    report = jf.analyze_runs([document])
    assert report == jf.FlakinessReport(1, ())
    assert json.loads(jf.render_json(report))["tests"] == []
    assert jf.render_markdown(report).endswith("| --- |\n")


def test_parse_nested_namespaced_bytes_and_bom():
    text = (
        '<testsuites xmlns="urn:x"><testsuite><testsuite>'
        f"{case('a', 'E', '0.5')}</testsuite>{case('b')}</testsuite></testsuites>"
    )
    expected = (
        jf.TestResult("c", "a", "failed", Decimal("0.5")),
        jf.TestResult("c", "b", "passed"),
    )
    assert sorted(jf.parse_junit_xml(text), key=lambda r: r.name) == list(expected)
    assert jf.parse_junit_xml("\ufeff" + suite()) == ()
    assert jf.parse_junit_xml(suite(case("é")).encode("utf-16"))[0].name == "é"


@pytest.mark.parametrize(
    "document",
    [
        "<!DOCTYPE testsuite><testsuite/>",
        '<?xml version="1.0"?><!-- x --><!DOCTYPE testsuite [<!ENTITY a "b">]>'
        "<testsuite>&a;</testsuite>",
        '<!DOCTYPE testsuite SYSTEM "file:///etc/passwd"><testsuite/>',
        '<!DOCTYPE t [<!ENTITY a "b">]><testsuite/>'.encode("utf-16"),
    ],
)
def test_dtd_rejected(document):
    with pytest.raises(jf.UnsafeXMLError):
        jf.parse_junit_xml(document)
    with pytest.raises(jf.UnsafeXMLError):
        jf.analyze_runs([suite(), document])


def test_doctype_text_in_comment_is_harmless():
    assert jf.parse_junit_xml("<testsuite><!-- <!DOCTYPE x> --></testsuite>") == ()


@pytest.mark.parametrize(
    "document",
    [
        "",
        "  ",
        b"",
        "<testsuite>",
        "<a:testsuite/>",
        "\ud800",
        b'<?xml version="1.0" encoding="nope"?><testsuite/>',
        "<html/>",
        "<testsuites><testcase name='a'/></testsuites>",
        "<testsuite><properties><testcase name='a'/></properties></testsuite>",
        "<testsuite><testsuites/></testsuite>",
        "<testsuite><error/></testsuite>",
        "<testsuite><testcase/></testsuite>",
        "<testsuite><testcase name=' '/></testsuite>",
    ],
)
def test_malformed_rejected(document):
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_xml(document)


@pytest.mark.parametrize(
    "time",
    ["0", "1.", ".5", "1.2E-5", "1000000000", "1e-100", "1" + " " * 3, "0" * 128],
)
def test_valid_times(time):
    result = jf.parse_junit_xml(suite(case("t", time=time)))[0]
    assert result.duration == Decimal(time.strip())


@pytest.mark.parametrize(
    "time",
    ["", "-1", "nan", "inf", "1,000", "1_0", "1000000000.1", "1e-101",
     "1e999999999999999999999", "0" * 129],
)
def test_invalid_times(time):
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_xml(suite(case("t", time=time)))


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case("t", time=str(i))) for i in range(count, 0, -1)]
    assert jf.analyze_runs(runs).tests[0].duration_p95 == expected


def test_duplicates_in_one_run():
    run = suite(case("t", "P", "2"), case("t", "F", "1"), case("t", "S", "9"))
    test = jf.analyze_runs([run]).tests[0]
    assert test.outcomes == ("failed",)
    assert test.durations == (Decimal(2),)


def test_ranking_and_json():
    def run(a: str, b: str, c: str, d: str) -> str:
        return suite(case("ok", a), case("bad", b), case("wobble", c), case("reg", d))

    runs = [run("P", "F", "P", "P"), run("P", "F", "F", "P"), run("P", "F", "P", "F")]
    report = jf.analyze_runs(runs)
    text = jf.render_json(report)
    assert text == jf.render_json(jf.analyze_runs(tuple(runs)))
    rows = json.loads(text)["tests"]
    assert [r["name"] for r in rows] == ["wobble", "bad", "reg", "ok"]
    assert rows[0] == {
        "rank": 1,
        "classname": "c",
        "name": "wobble",
        "classification": "flaky",
        "flakiness": "1/1",
        "failure_count": 1,
        "pass_count": 2,
        "skip_count": 0,
        "pass_rate": "2/3",
        "duration_p95": None,
        "outcomes": ["passed", "failed", "passed"],
    }


def test_markdown_table_and_escaping():
    report = jf.analyze_runs([suite(case("a|b&#10;c", time="1.500"))])
    assert jf.render_markdown(report).splitlines()[-1] == (
        "| 1 | c | a\\|b\\nc | stable_pass | 0/1 | 0 | 1 | 0 | 1/1 | 1.5 |"
    )


@pytest.mark.parametrize("value", [None, 1, bytearray(b"<testsuite/>")])
def test_parse_type_error(value):
    with pytest.raises(TypeError):
        jf.parse_junit_xml(value)


@pytest.mark.parametrize("value", [None, "<testsuite/>", b"x", {"<testsuite/>"}, [1]])
def test_analyze_type_error(value):
    with pytest.raises(TypeError):
        jf.analyze_runs(value)


@pytest.mark.parametrize("value", [[], ()])
def test_analyze_empty(value):
    with pytest.raises(ValueError):
        jf.analyze_runs(value)


@pytest.mark.parametrize("render", [jf.render_json, jf.render_markdown])
def test_render_type_error(render):
    with pytest.raises(TypeError):
        render({})


@pytest.mark.parametrize(
    ("factory", "error"),
    [
        (lambda: jf.TestResult(1, "a", "passed"), TypeError),
        (lambda: jf.TestResult("", "", "passed"), ValueError),
        (lambda: jf.TestResult("", "a", 1), TypeError),
        (lambda: jf.TestResult("", "a", "x"), ValueError),
        (lambda: jf.TestResult("", "a", "passed", 1.0), TypeError),
        (lambda: jf.TestResult("", "a", "passed", Decimal("NaN")), ValueError),
        (lambda: jf.TestTriage("", "a", ["passed"]), TypeError),
        (lambda: jf.TestTriage("", "a", (1,)), TypeError),
        (lambda: jf.TestTriage("", "a", ("x",)), ValueError),
        (lambda: jf.TestTriage("", "a", ("skipped",)), ValueError),
        (lambda: jf.TestTriage("", "a", ("passed",), (Decimal(-1),)), ValueError),
        (lambda: jf.TestTriage("", "a", ("passed",), (Decimal(1),) * 2), ValueError),
        (lambda: jf.FlakinessReport(True, ()), TypeError),
        (lambda: jf.FlakinessReport(0, ()), ValueError),
        (lambda: jf.FlakinessReport(1, []), TypeError),
        (lambda: jf.FlakinessReport(1, (1,)), TypeError),
        (
            lambda: jf.FlakinessReport(2, (jf.TestTriage("", "a", ("passed",)),)),
            ValueError,
        ),
        (lambda: jf.FlakinessReport(1, (), ("ab",)), TypeError),
        (lambda: jf.FlakinessReport(1, (), (("a",),)), ValueError),
        (lambda: jf.FlakinessReport(1, (), (("", "a"), ("", "a"))), ValueError),
    ],
)
def test_record_validation(factory, error):
    with pytest.raises(error):
        factory()
