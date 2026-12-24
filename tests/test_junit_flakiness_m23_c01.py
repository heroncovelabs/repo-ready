"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_m23_c01 as jf

CHILDREN = {"P": "", "F": "<failure/>", "E": "<error/>", "S": "<skipped/>"}


def case(name: str, code: str = "P", time: str | None = None) -> str:
    timing = "" if time is None else f' time="{time}"'
    return f'<testcase name="{name}"{timing}>{CHILDREN[code]}</testcase>'


def suite(*cases: str) -> str:
    return f"<testsuite>{''.join(cases)}</testsuite>"


def entry_for(codes: str) -> jf.TriageEntry:
    return jf.classify_runs([suite(case("t", c)) for c in codes]).tests[0]


@pytest.mark.parametrize(
    "codes, kind, rate, flakiness",
    [
        ("P", jf.STABLE_PASS, Fraction(1), Fraction(0)),
        ("F", jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("FE", jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("PF", jf.NEWLY_REGRESSED, Fraction(1, 2), Fraction(0)),
        ("PPFF", jf.NEWLY_REGRESSED, Fraction(1, 2), Fraction(0)),
        ("PSFS", jf.NEWLY_REGRESSED, Fraction(1, 2), Fraction(0)),
        ("FP", jf.FLAKY, Fraction(1, 2), Fraction(1)),
        ("PFP", jf.FLAKY, Fraction(2, 3), Fraction(1)),
        ("PFFP", jf.FLAKY, Fraction(1, 2), Fraction(2, 3)),
    ],
)
def test_transitions(codes, kind, rate, flakiness):
    entry = entry_for(codes)
    assert (entry.classification, entry.pass_rate, entry.flakiness) == (
        kind,
        rate,
        flakiness,
    )


def test_rerun_and_duplicate_cases_are_flaky():
    rerun = suite('<testcase name="t"><flakyFailure/></testcase>')
    entry = jf.classify_runs([rerun]).tests[0]
    assert (entry.classification, entry.failure_count) == (jf.FLAKY, 0)
    entry = jf.classify_runs([suite(case("t"), case("t", "F"))]).tests[0]
    assert (entry.history, entry.classification) == ((jf.MIXED,), jf.FLAKY)


def test_skipped_and_absent():
    report = jf.classify_runs(
        [suite(case("s", "S"), case("t")), suite(case("s", "S"))]
    )
    assert report.skipped_only == ("s",)
    assert report.tests[0].history == (jf.PASSED, jf.ABSENT)
    assert "Skipped only:\n\n- s\n" in jf.render_markdown(report)


@pytest.mark.parametrize("status", ["notrun", "disabled", "SKIPPED"])
def test_skip_status_attribute(status):
    xml = suite(f'<testcase name="t" status="{status}"/>')
    assert jf.parse_junit_run(xml)[0].status == jf.SKIPPED


@pytest.mark.parametrize("xml", ["<testsuites/>", "<testsuite></testsuite>"])
def test_empty_suites(xml):
    report = jf.classify_runs([xml])
    assert (report.tests, report.skipped_only) == ((), ())
    assert jf.render_markdown(report).count("\n") == 2
    assert json.loads(jf.render_json(report))["tests"] == []


def test_nesting_namespace_bytes_bom_and_classname():
    xml = (
        '<testsuites xmlns="urn:x"><testsuite><testsuite>'
        '<testcase classname="c" name="a"/></testsuite>'
        '<testcase name="b"><system-out>&lt;!DOCTYPE</system-out></testcase>'
        "</testsuite></testsuites>"
    )
    for data in (xml, "\ufeff" + xml, xml.encode("utf-16")):
        assert [c.test_id for c in jf.parse_junit_run(data)] == ["c.a", "b"]


@pytest.mark.parametrize(
    "xml",
    [
        '<!DOCTYPE testsuite><testsuite/>',
        '<!DOCTYPE t [<!ENTITY a "aaaa">]><testsuite>&a;</testsuite>',
        '<?xml version="1.0"?><!-- c --><!DOCTYPE t SYSTEM "file:///x">'
        "<testsuite/>",
    ],
)
def test_doctype_rejected(xml):
    for data in (xml, xml.replace('<?xml version="1.0"?>', "").encode("utf-16")):
        with pytest.raises(jf.UnsafeXMLError):
            jf.parse_junit_run(data)
    with pytest.raises(jf.UnsafeXMLError, match="run 0"):
        jf.classify_runs([xml])


@pytest.mark.parametrize(
    "xml",
    [
        "",
        "  ",
        b"",
        "<testsuite>",
        "<html/>",
        "<testsuite>&undefined;</testsuite>",
        b'<?xml version="1.0" encoding="nope"?><testsuite/>',
        "<testsuites><testcase name='a'/></testsuites>",
        "<testsuite><properties><testcase name='a'/></properties></testsuite>",
        "<testsuite><error/></testsuite>",
        "<testsuite><testcase/></testsuite>",
        "<testsuite><testcase name=' '/></testsuite>",
        "<testsuite><testcase name='a' classname=' '/></testsuite>",
        "<testsuite><testcase name='a'><rerunFailure/></testcase></testsuite>",
    ],
)
def test_invalid_documents(xml):
    with pytest.raises(ValueError):
        jf.parse_junit_run(xml)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("0", "0"),
        (".5", "0.5"),
        ("1,234.50", "1234.50"),
        ("1e-999", "1e-999"),
        ("1000000000", "1000000000"),
    ],
)
def test_valid_times(raw, expected):
    parsed = jf.parse_junit_run(suite(case("t", time=raw)))
    assert parsed[0].duration == Decimal(expected)


@pytest.mark.parametrize(
    "raw", ["", "-1", "NaN", "inf", "1,23", "x", "1e-1000", "1000000000.1"]
)
def test_invalid_times(raw):
    with pytest.raises(ValueError):
        jf.parse_junit_run(suite(case("t", time=raw)))


@pytest.mark.parametrize("count, expected", [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case("t", time=str(i))) for i in range(count, 0, -1)]
    assert jf.classify_runs(runs).tests[0].duration_p95 == expected


def test_ranking_and_exact_output():
    runs = [
        suite(case("ok"), case("reg"), case("bad", "F"), case("a|b", "P", "1.50")),
        suite(case("ok"), case("reg"), case("bad", "F"), case("a|b", "F")),
        suite(case("ok"), case("reg", "F"), case("bad", "F"), case("a|b")),
    ]
    report = jf.classify_runs(runs)
    assert [e.test_id for e in report.tests] == ["a|b", "bad", "reg", "ok"]
    data = json.loads(jf.render_json(report))
    assert data["tests"][0] == {
        "classification": "flaky",
        "duration_p95": "1.5",
        "executed_runs": 3,
        "failure_count": 1,
        "flakiness": "1/1",
        "history": ["passed", "failed", "passed"],
        "pass_rate": "2/3",
        "passed_runs": 2,
        "test_id": "a|b",
    }
    markdown = jf.render_markdown(report)
    assert markdown.splitlines()[2] == "| a\\|b | flaky | 1/1 | 1 | 2/3 | 1.5 |"
    assert markdown.splitlines()[3] == "| bad | stable_fail | 0/1 | 3 | 0/3 | - |"
    assert jf.render_json(jf.classify_runs(tuple(runs))) == jf.render_json(report)


@pytest.mark.parametrize("bad", [None, 1, "<testsuite/>", b"<testsuite/>", {"a"}])
def test_runs_type(bad):
    with pytest.raises(TypeError):
        jf.classify_runs(bad)


def test_argument_errors():
    with pytest.raises(ValueError):
        jf.classify_runs([])
    with pytest.raises(TypeError, match="run 1"):
        jf.classify_runs(["<testsuite/>", None])
    with pytest.raises(TypeError):
        jf.parse_junit_run(None)
    for render in (jf.render_json, jf.render_markdown):
        with pytest.raises(TypeError):
            render({})


ENTRY = jf.TriageEntry("t", (jf.PASSED,))


@pytest.mark.parametrize(
    "factory, args, error",
    [
        (jf.CaseResult, (1, jf.PASSED), TypeError),
        (jf.CaseResult, (" ", jf.PASSED), ValueError),
        (jf.CaseResult, ("t", 1), TypeError),
        (jf.CaseResult, ("t", "odd"), ValueError),
        (jf.CaseResult, ("t", jf.PASSED, 1.0), TypeError),
        (jf.CaseResult, ("t", jf.PASSED, Decimal(-1)), ValueError),
        (jf.TriageEntry, ("t", [jf.PASSED]), TypeError),
        (jf.TriageEntry, ("t", (1,)), TypeError),
        (jf.TriageEntry, ("t", ("odd",)), ValueError),
        (jf.TriageEntry, ("t", ()), ValueError),
        (jf.TriageEntry, ("t", (jf.SKIPPED,)), ValueError),
        (jf.TriageEntry, ("t", (jf.PASSED,), (Decimal("NaN"),)), ValueError),
        (jf.TriageReport, (True, ()), TypeError),
        (jf.TriageReport, (0, ()), ValueError),
        (jf.TriageReport, (1, []), TypeError),
        (jf.TriageReport, (1, ("t",)), TypeError),
        (jf.TriageReport, (2, (ENTRY,)), ValueError),
        (jf.TriageReport, (1, (ENTRY,), ("t",)), ValueError),
        (jf.TriageReport, (1, (), ("b", "a")), ValueError),
        (
            jf.TriageReport,
            (1, (ENTRY, jf.TriageEntry("u", (jf.FAILED,)))),
            ValueError,
        ),
    ],
)
def test_model_validation(factory, args, error):
    with pytest.raises(error):
        factory(*args)
