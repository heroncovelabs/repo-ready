"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_m23_a01 as mod

P = ""
F = "<failure/>"
S = "<skipped/>"


def case(body: str = P, name: str = "t", attrs: str = 'classname="c"') -> str:
    return f'<testcase name="{name}" {attrs}>{body}</testcase>'


def suite(*cases: str) -> str:
    return f"<testsuite>{''.join(cases)}</testsuite>"


def only(*bodies: str) -> mod.TestTriage:
    (test,) = mod.analyze_runs([suite(case(body)) for body in bodies]).tests
    return test


@pytest.mark.parametrize(
    ("bodies", "expected", "rate", "score"),
    [
        ((P, P), mod.STABLE_PASS, Fraction(1), Fraction(0)),
        ((F, F), mod.STABLE_FAIL, Fraction(0), Fraction(0)),
        ((F,), mod.STABLE_FAIL, Fraction(0), Fraction(0)),
        ((P, F), mod.NEWLY_REGRESSED, Fraction(1, 2), Fraction(0)),
        ((P, S, F, F), mod.NEWLY_REGRESSED, Fraction(1, 3), Fraction(0)),
        ((F, P), mod.FLAKY, Fraction(1, 2), Fraction(1)),
        ((P, F, P), mod.FLAKY, Fraction(2, 3), Fraction(1)),
        ((P, P, F, F, P), mod.FLAKY, Fraction(3, 5), Fraction(1, 2)),
    ],
)
def test_transitions(bodies, expected, rate, score):
    test = only(*bodies)
    assert (test.classification, test.pass_rate, test.flakiness) == (
        expected,
        rate,
        score,
    )


@pytest.mark.parametrize("tag", ["flakyFailure", "flakyError"])
def test_surefire_flaky_retry(tag):
    test = only(f"<{tag}/>")
    assert (test.classification, test.passed, test.failed) == (mod.FLAKY, 1, 1)


@pytest.mark.parametrize("tag", ["rerunFailure", "rerunError"])
def test_surefire_reruns_count_as_failures(tag):
    test = only(f"<error/><{tag}/>")
    assert (test.classification, test.failed) == (mod.STABLE_FAIL, 2)


def test_duplicate_cases_in_one_run_are_flaky():
    (test,) = mod.analyze_runs([suite(case(P), case(F))]).tests
    assert test.classification == mod.FLAKY


def test_skips_are_excluded_from_rate_and_duration():
    runs = [
        suite(case(attrs='classname="c" time="1"'), case(S, "never")),
        suite(case(S, attrs='classname="c" time="9"'), case(S + F, "both")),
    ]
    report = mod.analyze_runs(runs)
    by_name = {t.name: t for t in report.tests}
    assert (by_name["t"].skipped, by_name["t"].pass_rate) == (1, 1)
    assert by_name["t"].duration_p95 == Decimal("1")
    assert by_name["both"].classification == mod.STABLE_FAIL
    assert report.skipped_only == (("c", "never"),)


@pytest.mark.parametrize(
    "attrs", ['status="notrun"', 'result="skipped"', 'result="suppressed"']
)
def test_googletest_skip_markers(attrs):
    assert mod.parse_junit_run(suite(case(attrs=attrs)))[0].attempts == ()


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case(attrs=f'time="{i}"')) for i in range(count, 0, -1)]
    assert mod.analyze_runs(runs).tests[0].duration_p95 == Decimal(expected)


def test_suite_name_replaces_missing_classname():
    xml = (
        '<testsuites><testsuite name="a">' + case(attrs="") + "</testsuite>"
        '<testsuite name="b"><testsuite name="n">' + case(attrs="") +
        "</testsuite></testsuite></testsuites>"
    )
    assert [c.classname for c in mod.parse_junit_run(xml)] == ["a", "n"]


def test_namespaces_bom_declaration_and_comment():
    xml = (
        '\ufeff<?xml version="1.0" encoding="UTF-8"?><!-- <!DOCTYPE x> -->'
        '<j:testsuite xmlns:j="urn:j"><j:testcase name="t"><j:failure/>'
        "<j:system-out><![CDATA[<!DOCTYPE html>]]></j:system-out>"
        "</j:testcase></j:testsuite>"
    )
    assert mod.parse_junit_run(xml)[0].attempts == (mod.FAILED,)


@pytest.mark.parametrize("xml", ["<testsuites/>", "<testsuite/>"])
def test_empty_suites(xml):
    report = mod.analyze_runs([xml])
    assert (report.tests, report.skipped_only) == ((), ())
    assert json.loads(mod.to_json(report))["tests"] == []
    assert mod.to_markdown(report).endswith("| --- |\n")


@pytest.mark.parametrize(
    "xml",
    [
        '<!DOCTYPE testsuite><testsuite/>',
        '<!DOCTYPE t [<!ENTITY a "b">]><testsuite>&a;</testsuite>',
        '<?xml version="1.0"?> <!-- c --> <!DOCTYPE t SYSTEM "file:///x"><testsuite/>',
        '<!ENTITY a "b"><testsuite/>',
    ],
)
def test_declarations_are_rejected(xml):
    with pytest.raises(mod.UnsafeXMLError):
        mod.analyze_runs([xml])


@pytest.mark.parametrize(
    "prefix",
    ["\ufeff", "\ufeff\ufeff", "\ufeff\ufeff\ufeff", " \ufeff", "<!-- c -->\ufeff"],
)
def test_byte_order_marks_do_not_hide_declarations(prefix):
    xml = (
        prefix + '<!DOCTYPE t [<!ENTITY a "b">]>'
        '<testsuite><testcase name="&a;"/></testsuite>'
    )
    with pytest.raises(mod.UnsafeXMLError):
        mod.parse_junit_run(xml)


def test_only_one_byte_order_mark_is_accepted():
    assert mod.parse_junit_run("\ufeff<testsuite/>") == ()
    with pytest.raises(mod.JUnitParseError):
        mod.parse_junit_run("\ufeff\ufeff<testsuite/>")


@pytest.mark.parametrize(
    "xml",
    [
        "",
        " \n",
        "<testsuite>",
        "<!-- unterminated",
        "<testsuite>\ud800</testsuite>",
        "<html/>",
        "<testsuites><testcase name='t'/></testsuites>",
        "<testsuite><properties><testcase name='t'/></properties></testsuite>",
        "<testsuite><properties><testsuite/></properties></testsuite>",
        suite("<testcase/>"),
        suite(case(name=" ")),
        suite(case("<testcase name='x'/>")),
        suite(case("<flakyFailure/><failure/>")),
        suite(case("<flakyFailure/><skipped/>")),
        suite(case("<rerunFailure/>")),
    ],
)
def test_malformed_reports(xml):
    with pytest.raises(mod.JUnitParseError):
        mod.parse_junit_run(xml)


@pytest.mark.parametrize("value", ["", "-1", "nan", "inf", "1,000", "1e1000", "x"])
def test_invalid_time(value):
    with pytest.raises(mod.JUnitParseError):
        mod.parse_junit_run(suite(case(attrs=f'time="{value}"')))


@pytest.mark.parametrize(
    "value", ["0", "1000000000", ".5", "2.", "1.5e-3", "1" * mod.MAX_TIME_CHARS]
)
def test_time_limits_inside(value):
    text = value if len(value) < mod.MAX_TIME_CHARS else "0" * 63 + "1"
    result = mod.parse_junit_run(suite(case(attrs=f'time="{text}"')))
    assert result[0].duration == Decimal(text)


@pytest.mark.parametrize("value", ["1000000000.1", "0" * 64 + "1"])
def test_time_limits_outside(value):
    with pytest.raises(mod.JUnitParseError):
        mod.parse_junit_run(suite(case(attrs=f'time="{value}"')))


def test_size_limit(monkeypatch):
    xml = "<testsuite/>"
    monkeypatch.setattr(mod, "MAX_XML_CHARS", len(xml))
    assert mod.parse_junit_run(xml) == ()
    with pytest.raises(mod.JUnitParseError):
        mod.parse_junit_run(xml + " ")


def test_run_count_limits():
    assert mod.analyze_runs(["<testsuite/>"] * mod.MAX_RUNS).run_count == mod.MAX_RUNS
    for runs in ([], ["<testsuite/>"] * (mod.MAX_RUNS + 1)):
        with pytest.raises(ValueError):
            mod.analyze_runs(runs)


@pytest.mark.parametrize("runs", [None, "<testsuite/>", [b"<testsuite/>"], [None]])
def test_analyze_type_errors(runs):
    with pytest.raises(TypeError):
        mod.analyze_runs(runs)


@pytest.mark.parametrize("func", [mod.parse_junit_run, mod.to_json, mod.to_markdown])
def test_argument_type_errors(func):
    with pytest.raises(TypeError):
        func(b"<testsuite/>")


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((1, "t", mod.STABLE_PASS, 1, 0, 0, 0, None), TypeError),
        (("c", " ", mod.STABLE_PASS, 1, 0, 0, 0, None), ValueError),
        (("c", "t", None, 1, 0, 0, 0, None), TypeError),
        (("c", "t", "other", 1, 0, 0, 0, None), ValueError),
        (("c", "t", mod.STABLE_PASS, True, 0, 0, 0, None), TypeError),
        (("c", "t", mod.STABLE_PASS, 1, 0, -1, 0, None), ValueError),
        (("c", "t", mod.STABLE_PASS, 0, 0, 0, 0, None), ValueError),
        (("c", "t", mod.FLAKY, 1, 1, 0, 2, None), ValueError),
        (("c", "t", mod.STABLE_PASS, 1, 0, 0, 0, 1.0), TypeError),
        (("c", "t", mod.STABLE_PASS, 1, 0, 0, 0, Decimal("NaN")), ValueError),
    ],
)
def test_triage_validation(args, error):
    with pytest.raises(error):
        mod.TestTriage(*args)


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((True, (), ()), TypeError),
        ((0, (), ()), ValueError),
        ((mod.MAX_RUNS + 1, (), ()), ValueError),
        ((1, [], ()), TypeError),
        ((1, (None,), ()), TypeError),
        ((1, (), ("t",)), TypeError),
        ((1, (), (("c", ""),)), ValueError),
        ((1, (), (("c", "t"), ("c", "t"))), ValueError),
    ],
)
def test_report_validation(args, error):
    with pytest.raises(error):
        mod.FlakinessReport(*args)


def test_ranking_and_deterministic_output():
    first = suite(
        case(P, "pass"),
        case(F, "fail"),
        case(P, "flaky", 'classname="c" time="1.50"'),
        case(P, "reg"),
        case(S, "skip"),
    )
    second = suite(
        case(P, "pass"),
        case(F, "fail"),
        case(F, "flaky"),
        case(F, "reg"),
    )
    third = suite(case(P, "flaky"))
    report = mod.analyze_runs([first, second, third])
    assert [t.name for t in report.tests] == ["flaky", "fail", "reg", "pass"]

    text = mod.to_json(report)
    assert text == mod.to_json(mod.analyze_runs((first, second, third)))
    data = json.loads(text)
    assert data["tests"][0] == {
        "rank": 1,
        "classname": "c",
        "name": "flaky",
        "classification": "flaky",
        "flakiness": "1/1",
        "pass_rate": "2/3",
        "passed": 2,
        "failed": 1,
        "skipped": 0,
        "duration_p95": "1.5",
    }
    assert data["skipped_only"] == [{"classname": "c", "name": "skip"}]

    markdown = mod.to_markdown(report)
    assert "| 1 | c.flaky | flaky | 1/1 | 1 | 2 | 0 | 2/3 | 1.5 |" in markdown
    assert "| 2 | c.fail | stable\\_fail" not in markdown
    assert "| 2 | c.fail | stable_fail | 0/1 | 2 | 0 | 0 | 0/1 | - |" in markdown
    assert markdown.endswith("- c.skip\n")


def test_markdown_escapes_names():
    xml = suite(case(F, "a|b&#10;&lt;c&gt;"))
    markdown = mod.to_markdown(mod.analyze_runs([xml]))
    assert "c.a\\|b &lt;c&gt;" in markdown
