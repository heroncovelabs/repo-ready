"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_m23_b01 as jf

_CHILD = {"P": "", "F": "<failure/>", "E": "<error/>", "S": "<skipped/>"}


def case(name: str, code: str = "P", time: str | None = None, cls: str = "c") -> str:
    timing = "" if time is None else f' time="{time}"'
    return f'<testcase classname="{cls}" name="{name}"{timing}>{_CHILD[code]}</testcase>'


def suite(*cases: str) -> str:
    return "<testsuite>" + "".join(cases) + "</testsuite>"


def history(codes: str) -> jf.TestTriage:
    return jf.analyze_junit_runs([suite(case("t", c)) for c in codes]).tests[0]


@pytest.mark.parametrize(
    ("codes", "category", "rate", "score"),
    [
        ("P", jf.STABLE_PASS, Fraction(1), Fraction(0)),
        ("PSP", jf.STABLE_PASS, Fraction(1), Fraction(0)),
        ("F", jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("FSE", jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ("PF", jf.NEWLY_REGRESSED, Fraction(1, 2), Fraction(0)),
        ("PPSFF", jf.NEWLY_REGRESSED, Fraction(1, 2), Fraction(0)),
        ("FP", jf.FLAKY, Fraction(1, 2), Fraction(1)),
        ("PFP", jf.FLAKY, Fraction(2, 3), Fraction(1)),
        ("PPFP", jf.FLAKY, Fraction(3, 4), Fraction(2, 3)),
    ],
)
def test_transitions(codes, category, rate, score):
    test = history(codes)
    assert (test.category, test.pass_rate, test.flakiness) == (category, rate, score)


def test_skipped_only_and_absent_runs():
    report = jf.analyze_junit_runs(
        [suite(case("s", "S", "5"), case("t", "P")), suite(case("s", "S")), suite()]
    )
    assert report.run_count == 3
    assert report.unclassified == (("c", "s"),)
    assert [(t.name, t.outcomes) for t in report.tests] == [("t", ("passed",))]


def test_duplicates_in_one_run_take_worst_outcome_and_keep_all_timings():
    report = jf.analyze_junit_runs(
        [suite(case("t", "P", "1"), case("t", "F", "2"), case("t", "S", "9"))]
    )
    (test,) = report.tests
    assert test.outcomes == ("failed",)
    assert test.durations == (Decimal("1"), Decimal("2"))


def test_same_name_in_different_classes_is_distinct():
    report = jf.analyze_junit_runs(
        [suite(case("t", cls="a"), case("t", cls="b"), case("t", cls=""))]
    )
    assert [t.classname for t in report.tests] == ["", "a", "b"]


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    durations = tuple(Decimal(n) for n in range(count, 0, -1))
    assert jf.TestTriage("c", "t", ("passed",), durations).duration_p95 == expected


def test_p95_is_exact_and_optional():
    runs = [suite(case("t", time="0.1000000000000000000000000000001"))]
    assert '"0.1000000000000000000000000000001"' in jf.render_json(
        jf.analyze_junit_runs(runs)
    )
    assert history("P").duration_p95 is None


@pytest.mark.parametrize("xml", ["<testsuites/>", "<testsuite/>", "\ufeff<testsuite/>"])
def test_empty_suites(xml):
    assert jf.parse_junit_xml(xml) == ()
    report = jf.analyze_junit_runs([xml])
    assert json.loads(jf.render_json(report)) == {
        "run_count": 1,
        "tests": [],
        "unclassified": [],
    }
    assert jf.render_markdown(report) == (
        "# Flaky test triage\n\nRuns analyzed: 1\n\nNo executed tests.\n"
    )


def test_nested_namespaced_document_in_order():
    xml = (
        '<?xml version="1.0" encoding="ISO-8859-1"?><!-- <!DOCTYPE x> -->'
        '<j:testsuites xmlns:j="urn:j"><j:testsuite><j:properties/>'
        '<j:testsuite><j:testcase name="é"><j:error/></j:testcase></j:testsuite>'
        '<j:testcase name="b"><j:system-out><![CDATA[<!ENTITY]]></j:system-out>'
        "</j:testcase></j:testsuite></j:testsuites>"
    )
    assert jf.parse_junit_xml(xml) == (
        jf.CaseResult("", "é", "failed"),
        jf.CaseResult("", "b", "passed"),
    )


@pytest.mark.parametrize(
    "prolog",
    [
        "<!DOCTYPE testsuite>",
        '<?xml version="1.0"?>\n<!-- c --> <!DOCTYPE testsuite [<!ENTITY a "aaaa">]>',
        '<?pi x?><!DOCTYPE testsuite SYSTEM "file:///etc/passwd">',
        '<!ENTITY a "b">',
        "\ufeff<!DOCTYPE testsuite>",
    ],
)
def test_entity_payloads_rejected(prolog):
    with pytest.raises(jf.JUnitParseError, match="DOCTYPE and ENTITY"):
        jf.parse_junit_xml(prolog + "<testsuite/>")


@pytest.mark.parametrize("boms", [2, 3])
@pytest.mark.parametrize(
    "document",
    [
        "<!DOCTYPE testsuite [<!ENTITY a 'x'>]><testsuite>&a;</testsuite>",
        "<!DOCTYPE testsuite [<!ENTITY a 'x'>]><testsuite/>",
        "<testsuite/>",
    ],
)
def test_repeated_byte_order_marks_fail_closed(boms, document):
    with pytest.raises(jf.JUnitParseError, match="byte-order mark"):
        jf.parse_junit_xml("\ufeff" * boms + document)


@pytest.mark.parametrize(
    "xml",
    [
        "",
        "  \n",
        "<testsuite>",
        "<!-- unterminated",
        "<testsuite>&undefined;</testsuite>",
        "<testsuite/><!DOCTYPE x>",
        "<testsuite>\ud800</testsuite>",
        "<html/>",
        '<testcase name="t"/>',
        '<testsuites><testcase name="t"/></testsuites>',
        "<testsuite><testcase/></testsuite>",
        '<testsuite><testcase name=" "/></testsuite>',
    ],
)
def test_invalid_documents(xml):
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_xml(xml)


@pytest.mark.parametrize(
    "time", ["0", ".5", "2.", "1e-99", "1000000000", "1e9", "0" * 63 + "1"]
)
def test_accepted_times(time):
    (result,) = jf.parse_junit_xml(suite(case("t", time=time)))
    assert result.duration == Decimal(time)


@pytest.mark.parametrize(
    "time",
    ["", " 1", "-1", "+1", "1,000", "nan", "inf", "1e-100", "1000000000.1", "0" * 65],
)
def test_rejected_times(time):
    with pytest.raises(jf.JUnitParseError):
        jf.parse_junit_xml(suite(case("t", time=time)))


@pytest.mark.parametrize("value", [None, b"<testsuite/>", 1])
def test_parse_type_errors(value):
    with pytest.raises(TypeError):
        jf.parse_junit_xml(value)


@pytest.mark.parametrize("runs", [None, "<testsuite/>", {"<testsuite/>"}, [b"x"]])
def test_analyze_type_errors(runs):
    with pytest.raises(TypeError):
        jf.analyze_junit_runs(runs)


def test_analyze_value_errors():
    with pytest.raises(ValueError, match="empty"):
        jf.analyze_junit_runs([])
    with pytest.raises(jf.JUnitParseError, match="run 1"):
        jf.analyze_junit_runs(("<testsuite/>", "<bad"))


@pytest.mark.parametrize("render", [jf.render_json, jf.render_markdown])
def test_render_type_errors(render):
    with pytest.raises(TypeError):
        render({})


@pytest.mark.parametrize(
    ("factory", "args", "error"),
    [
        (jf.CaseResult, (1, "t", "passed"), TypeError),
        (jf.CaseResult, ("c", None, "passed"), TypeError),
        (jf.CaseResult, ("c", "", "passed"), ValueError),
        (jf.CaseResult, ("c", "t", 1), TypeError),
        (jf.CaseResult, ("c", "t", "other"), ValueError),
        (jf.CaseResult, ("c", "t", "passed", 1.0), TypeError),
        (jf.CaseResult, ("c", "t", "passed", Decimal("-1")), ValueError),
        (jf.CaseResult, ("c", "t", "passed", Decimal("NaN")), ValueError),
        (jf.TestTriage, ("c", "t", ["passed"]), TypeError),
        (jf.TestTriage, ("c", "t", (1,)), TypeError),
        (jf.TestTriage, ("c", "t", ("other",)), ValueError),
        (jf.TestTriage, ("c", "t", ()), ValueError),
        (jf.TestTriage, ("c", "t", ("skipped",)), ValueError),
        (jf.TestTriage, ("c", "t", ("passed",), (1,)), TypeError),
        (jf.FlakinessReport, (True, ()), TypeError),
        (jf.FlakinessReport, (0, ()), ValueError),
        (jf.FlakinessReport, (1, []), TypeError),
        (jf.FlakinessReport, (1, ("t",)), TypeError),
        (jf.FlakinessReport, (1, (), ("ab",)), TypeError),
        (jf.FlakinessReport, (1, (), (("c", ""),)), ValueError),
        (jf.FlakinessReport, (1, (), (("c", "t"), ("c", "t"))), ValueError),
        (
            jf.FlakinessReport,
            (1, (jf.TestTriage("c", "t", ("passed", "passed")),)),
            ValueError,
        ),
    ],
)
def test_constructor_validation(factory, args, error):
    with pytest.raises(error):
        factory(*args)


def test_ranking_and_deterministic_output():
    columns = {"a_pass": "PPPP", "b_reg": "PPPF", "c_fail": "FFFF",
               "d_some": "PPFP", "e_most": "PFPF"}
    runs = [suite(*(case(n, c[i], "1.50") for n, c in columns.items()))
            for i in range(4)]
    reordered = [suite(*(case(n, c[i], "1.50") for n, c in reversed(columns.items())))
                 for i in range(4)]
    report = jf.analyze_junit_runs(runs)
    expected = ["e_most", "d_some", "c_fail", "b_reg", "a_pass"]
    assert [t.name for t in report.tests] == expected
    other = jf.analyze_junit_runs(reordered)
    assert jf.render_json(report) == jf.render_json(other)
    assert jf.render_markdown(report) == jf.render_markdown(other)
    first = json.loads(jf.render_json(report))["tests"][0]
    assert first == {
        "rank": 1, "classname": "c", "name": "e_most", "category": "flaky",
        "flakiness": "1/1", "passes": 2, "failures": 2, "skips": 0,
        "pass_rate": "1/2", "duration_p95": "1.5",
    }
    assert (
        "| 1 | c | e\\_most | flaky | 1/1 | 2 | 2 | 0 | 1/2 | 1.5 |"
        in jf.render_markdown(report)
    )


def test_markdown_escaping_and_unclassified():
    report = jf.FlakinessReport(
        1, (jf.TestTriage("a|b", "<x>\ny", ("passed",)),), (("c", "s"),)
    )
    text = jf.render_markdown(report)
    assert "| 1 | a\\|b | &lt;x&gt; y | stable\\_pass |" in text
    assert "| 1/1 | - |\n" in text
    assert text.endswith("## Unclassified (only skipped)\n\n- class: c; test: s\n")
