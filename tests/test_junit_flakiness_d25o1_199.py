"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_d25o1_199 as jf

P = ""
F = "<failure/>"
S = "<skipped/>"


def case(name: str, body: str = P, attrs: str = "") -> str:
    return f'<testcase classname="c" name="{name}" {attrs}>{body}</testcase>'


def suite(*cases: str) -> str:
    return f"<testsuite>{''.join(cases)}</testsuite>"


def history(*bodies: str) -> jf.TestHistory:
    return jf.classify_runs([suite(case("t", body)) for body in bodies]).tests[0]


@pytest.mark.parametrize(
    ("bodies", "expected", "rate"),
    [
        ((P, P), jf.STABLE_PASS, Fraction(1)),
        ((F, F), jf.STABLE_FAIL, Fraction(0)),
        ((P, P, F), jf.NEWLY_REGRESSED, Fraction(2, 3)),
        ((P, F, S, F), jf.NEWLY_REGRESSED, Fraction(1, 3)),
        ((F, P), jf.FLAKY, Fraction(1, 2)),
        ((P, F, P), jf.FLAKY, Fraction(2, 3)),
        ((P, "<error/>"), jf.NEWLY_REGRESSED, Fraction(1, 2)),
    ],
)
def test_transitions(bodies, expected, rate):
    result = history(*bodies)
    assert result.classification == expected
    assert result.pass_rate == rate


def test_mixed_outcomes_within_one_run_are_flaky():
    report = jf.classify_runs([suite(case("t"), case("t", F))])
    assert report.tests[0].classification == jf.FLAKY


@pytest.mark.parametrize(
    ("body", "attempts"),
    [
        ("<flakyFailure/><flakyError/>", ("failed", "failed", "passed")),
        ("<failure/><rerunFailure/><rerunError/>", ("failed",) * 3),
    ],
)
def test_surefire_reruns(body, attempts):
    assert jf.parse_junit_xml(suite(case("t", body)))[0].attempts == attempts


@pytest.mark.parametrize(
    "attrs", ['status="notrun"', 'result="skipped"', 'result="suppressed"']
)
def test_skip_attributes(attrs):
    assert jf.parse_junit_xml(suite(case("t", P, attrs)))[0].attempts == ("skipped",)


def test_skipped_only_and_skip_counts():
    report = jf.classify_runs(
        [suite(case("a", S), case("b", S, 'time="9"')), suite(case("b", P, 'time="1"'))]
    )
    assert report.skipped_only == (("c", "a"),)
    assert report.tests[0].skipped == 1
    assert report.tests[0].duration_p95 == Decimal("1")


def test_empty_suites_and_namespaces():
    report = jf.classify_runs(["<testsuites/>", "<testsuite/>"])
    assert (report.run_count, report.tests, report.skipped_only) == (2, (), ())
    assert json.loads(jf.render_json(report))["tests"] == []
    assert jf.render_markdown(report).endswith("---: |\n")
    xml = '<testsuite xmlns="urn:x"><testcase name="n"/></testsuite>'
    assert jf.parse_junit_xml(xml)[0].classname == ""


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case("t", P, f'time="{i}"')) for i in range(count, 0, -1)]
    assert jf.classify_runs(runs).tests[0].duration_p95 == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0", "0"),
        (" 1.50 ", "1.50"),
        (".5", "0.5"),
        ("1,234.5", "1234.5"),
        ("1.2E-4", "0.00012"),
        ("1000000000", "1000000000"),
        ("1e-128", "1e-128"),
        ("0" * 31 + "1", "1"),
    ],
)
def test_valid_times(text, expected):
    parsed = jf.parse_junit_xml(suite(case("t", P, f'time="{text}"')))
    assert parsed[0].duration == Decimal(expected)


@pytest.mark.parametrize(
    "text",
    ["", " ", "-1", "+1", "nan", "inf", "1,23", "abc", "1000000000.1", "1e-129",
     "0" * 32 + "1", "1e9999999999999999999", "1e-9999999999999999999"],
)
def test_invalid_times(text):
    document = suite(case("t", P, f'time="{text}"'))
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_xml(document)
    with pytest.raises(jf.JUnitParseError):
        jf.classify_runs([document])


BOMB = '<!DOCTYPE testsuite [<!ENTITY a "boom">]><testsuite>&a;</testsuite>'


@pytest.mark.parametrize(
    "document",
    [
        BOMB,
        BOMB.encode("utf-16"),
        "<!-- x --><!DOCTYPE testsuite><testsuite/>",
        '<!DOCTYPE testsuite SYSTEM "file:///etc/passwd"><testsuite/>',
    ],
)
def test_doctype_and_entities_rejected(document):
    with pytest.raises(jf.JUnitParseError, match="DOCTYPE"):
        jf.parse_junit_xml(document)


def test_doctype_text_in_cdata_is_allowed():
    body = "<system-out><![CDATA[<!DOCTYPE html>]]></system-out>"
    assert len(jf.parse_junit_xml(suite(case("t", body)))) == 1


@pytest.mark.parametrize(
    "document",
    [
        "",
        "  ",
        b"",
        "<testsuite>",
        "<html/>",
        "<testsuite>&x;</testsuite>",
        '<?xml version="1.0" encoding="nope"?><testsuite/>'.encode(),
        "<testsuite>\ud800</testsuite>",
        "<testsuite><testcase/></testsuite>",
        suite(case(" ")),
    ],
)
def test_malformed_documents(document):
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_xml(document)


def test_bom_and_encoded_bytes():
    assert jf.parse_junit_xml("\ufeff<testsuite/>") == ()
    assert len(jf.parse_junit_xml(suite(case("é")).encode("utf-16"))) == 1


@pytest.mark.parametrize("value", [None, 1, bytearray(b"<testsuite/>")])
def test_parse_type_error(value):
    with pytest.raises(TypeError):
        jf.parse_junit_xml(value)


@pytest.mark.parametrize("value", [None, "<testsuite/>", b"x", {"a"}, [1]])
def test_classify_type_errors(value):
    with pytest.raises(TypeError):
        jf.classify_runs(value)


def test_classify_empty_runs():
    with pytest.raises(ValueError):
        jf.classify_runs([])


@pytest.mark.parametrize("render", [jf.render_json, jf.render_markdown])
def test_render_type_error(render):
    with pytest.raises(TypeError):
        render({})


def test_ranking_and_output():
    runs = [
        suite(case("ok"), case("bad", F), case("flip"), case("reg")),
        suite(case("ok"), case("bad", F), case("flip", F), case("reg")),
        suite(case("ok"), case("bad", F), case("flip"), case("reg", F)),
    ]
    report = jf.classify_runs(runs)
    assert [t.name for t in report.tests] == ["flip", "bad", "reg", "ok"]
    text = jf.render_json(report)
    assert text == jf.render_json(jf.classify_runs(tuple(runs)))
    first = json.loads(text)["tests"][0]
    assert (first["flakiness"], first["pass_rate"]) == ("1/1", "2/3")
    assert first["duration_p95"] is None
    assert "| 1 | c.flip | flaky | 1/1 | 1 | 2 | 0 | 2/3 | - |" in (
        jf.render_markdown(report)
    )


def test_markdown_escaping():
    report = jf.classify_runs([suite(case("a|b&#10;c"), case("x_y", S))])
    text = jf.render_markdown(report)
    assert "c.a\\|b\\\\nc" in text
    assert "- c.x\\_y" in text


GOOD_CASE = {"classname": "c", "name": "n", "attempts": ("passed",), "duration": None}
GOOD_HISTORY = {
    "classname": "c",
    "name": "n",
    "classification": "flaky",
    "passed": 1,
    "failed": 1,
    "skipped": 0,
    "transitions": 1,
    "duration_p95": None,
}


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"classname": None}, TypeError),
        ({"name": " "}, ValueError),
        ({"attempts": []}, TypeError),
        ({"attempts": ()}, ValueError),
        ({"attempts": ("x",)}, ValueError),
        ({"duration": 1.0}, TypeError),
        ({"duration": Decimal("-1")}, ValueError),
        ({"duration": Decimal("NaN")}, ValueError),
    ],
)
def test_case_result_validation(change, error):
    with pytest.raises(error):
        jf.CaseResult(**{**GOOD_CASE, **change})


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"name": 1}, TypeError),
        ({"classification": 1}, TypeError),
        ({"classification": "x"}, ValueError),
        ({"passed": True}, TypeError),
        ({"skipped": -1}, ValueError),
        ({"transitions": 0}, ValueError),
        ({"transitions": 2}, ValueError),
        ({"classification": "stable_pass"}, ValueError),
        ({"duration_p95": "1"}, TypeError),
    ],
)
def test_history_validation(change, error):
    with pytest.raises(error):
        jf.TestHistory(**{**GOOD_HISTORY, **change})


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (("1", (), ()), TypeError),
        ((0, (), ()), ValueError),
        ((1, [], ()), TypeError),
        ((1, (1,), ()), TypeError),
        ((1, (), ("ab",)), TypeError),
        ((1, (), (("c", ""),)), ValueError),
        ((1, (), (("c", "n"), ("c", "n"))), ValueError),
    ],
)
def test_report_validation(args, error):
    with pytest.raises(error):
        jf.FlakinessReport(*args)
