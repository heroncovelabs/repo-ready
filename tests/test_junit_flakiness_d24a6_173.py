"""Tests for the multi-run JUnit flakiness classifier."""

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_d24a6_173 as jf


def suite(*cases: str) -> str:
    return f"<testsuite>{''.join(cases)}</testsuite>"


def case(name: str = "t", body: str = "", attrs: str = "") -> str:
    return f'<testcase name="{name}" {attrs}>{body}</testcase>'


P = suite(case())
F = suite(case(body="<failure/>"))
S = suite(case(body="<skipped/>"))


@pytest.mark.parametrize(
    ("runs", "classification", "score", "rate"),
    [
        ([P], jf.STABLE_PASS, Fraction(0), Fraction(1)),
        ([P, S, P], jf.STABLE_PASS, Fraction(0), Fraction(1)),
        ([F, F], jf.STABLE_FAIL, Fraction(0), Fraction(0)),
        ([P, F], jf.NEWLY_REGRESSED, Fraction(0), Fraction(1, 2)),
        ([P, P, S, F, F], jf.NEWLY_REGRESSED, Fraction(0), Fraction(1, 2)),
        ([F, P], jf.FLAKY, Fraction(1, 3), Fraction(1, 2)),
        ([P, F, P], jf.FLAKY, Fraction(2, 5), Fraction(2, 3)),
    ],
)
def test_transitions(runs, classification, score, rate):
    (record,) = jf.analyze_runs(runs).tests
    assert record.classification == classification
    assert record.flakiness == score
    assert record.pass_rate == rate


@pytest.mark.parametrize("tag", ["flakyFailure", "flakyError"])
def test_surefire_retry_is_flaky(tag):
    (record,) = jf.analyze_runs([suite(case(body=f"<{tag}/>"))]).tests
    assert (record.classification, record.passed, record.flakiness) == (
        jf.FLAKY,
        1,
        Fraction(1),
    )


@pytest.mark.parametrize("tag", ["failure", "error", "rerunFailure", "rerunError"])
def test_failure_tags(tag):
    (result,) = jf.parse_junit_xml(suite(case(body=f"<{tag}/>")))
    assert result.status == jf.FAILED


@pytest.mark.parametrize(
    "attrs", ['status="notrun"', 'result="suppressed"', 'result="skipped"']
)
def test_not_run_attributes(attrs):
    (result,) = jf.parse_junit_xml(suite(case(attrs=attrs)))
    assert result.status == jf.SKIPPED


def test_duplicates_in_one_run():
    (record,) = jf.analyze_runs([suite(case(body="<failure/>"), case())]).tests
    assert (record.classification, record.failed, record.passed) == (jf.FLAKY, 1, 0)


def test_skipped_only_tests_are_listed_separately():
    report = jf.analyze_runs([S, S])
    assert report.tests == ()
    assert report.never_executed == ("t",)
    assert "## Never executed\n\n- t\n" in jf.render_markdown(report)


@pytest.mark.parametrize(
    "xml",
    [
        "<testsuite/>",
        "<testsuites/>",
        "<testsuites><testsuite/></testsuites>",
        b"<testsuite/>",
        "\ufeff<testsuite/>",
    ],
)
def test_empty_suites(xml):
    report = jf.analyze_runs([xml])
    assert (report.tests, report.never_executed) == ((), ())
    assert jf.render_markdown(report).endswith("| --- |\n")
    assert json.loads(jf.render_json(report))["tests"] == []


def test_namespaces_nesting_and_identifiers():
    xml = (
        '<testsuites xmlns="urn:x"><testsuite><testsuite>'
        '<testcase classname="C" name="a"/></testsuite>'
        '<testcase name="b"/></testsuite></testsuites>'
    )
    assert [c.test_id for c in jf.parse_junit_xml(xml)] == ["C::a", "b"]


def test_utf16_bytes():
    data = suite(case("é")).encode("utf-16")
    assert jf.parse_junit_xml(data)[0].test_id == "é"


@pytest.mark.parametrize(
    "xml",
    [
        "<!DOCTYPE testsuite><testsuite/>",
        '<!DOCTYPE testsuite [<!ENTITY a "aaaa">]><testsuite>&a;</testsuite>',
        '<!DOCTYPE testsuite SYSTEM "file:///etc/passwd"><testsuite/>',
        '<?xml version="1.0"?><!-- c --><!DOCTYPE testsuite><testsuite/>',
        "<!DOCTYPE testsuite><testsuite/>".encode("utf-16"),
    ],
)
def test_doctype_and_entities_rejected(xml):
    with pytest.raises(jf.UnsafeXMLError):
        jf.analyze_runs([P, xml])


def test_doctype_text_in_cdata_is_allowed():
    xml = suite(case(body="<system-out><![CDATA[<!DOCTYPE html>]]></system-out>"))
    assert jf.parse_junit_xml(xml)[0].status == jf.PASSED


@pytest.mark.parametrize(
    "xml",
    [
        "",
        "  \n",
        b"",
        "<testsuite>",
        '<!ENTITY a "b"><testsuite/>',
        "<html/>",
        "<testcase name='t'/>",
        "<testsuites><testcase name='t'/></testsuites>",
        suite("<properties><testcase name='t'/></properties>"),
        suite("<testcase/>"),
        suite(case("  ")),
        b'<?xml version="1.0" encoding="nope"?><testsuite/>',
        "<testsuite>\ud800</testsuite>",
    ],
)
def test_malformed_documents(xml):
    with pytest.raises(ValueError):
        jf.parse_junit_xml(xml)


@pytest.mark.parametrize("value", [None, 1, bytearray(b"<testsuite/>")])
def test_parse_type_errors(value):
    with pytest.raises(TypeError):
        jf.parse_junit_xml(value)
    with pytest.raises(TypeError):
        jf.analyze_runs([value])


@pytest.mark.parametrize("value", [None, P, b"x", {P}])
def test_runs_must_be_list_or_tuple(value):
    with pytest.raises(TypeError):
        jf.analyze_runs(value)


def test_run_count_limits():
    with pytest.raises(ValueError):
        jf.analyze_runs([])
    assert jf.analyze_runs([P] * jf.MAX_RUNS).run_count == jf.MAX_RUNS
    with pytest.raises(ValueError):
        jf.analyze_runs([P] * (jf.MAX_RUNS + 1))


def test_document_length_limit():
    padding = " " * (jf.MAX_XML_LENGTH - len("<testsuite></testsuite>"))
    xml = f"<testsuite>{padding}</testsuite>"
    assert jf.parse_junit_xml(xml) == ()
    with pytest.raises(ValueError):
        jf.parse_junit_xml(xml + " ")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0", "0"),
        ("1.50", "1.5"),
        (".5", "0.5"),
        ("1e-3", "0.001"),
        ("1,234.5", "1234.5"),
        ("1000000000", "1000000000"),
        ("1." + "0" * (jf.MAX_TIME_CHARS - 2), "1"),
    ],
)
def test_valid_times(text, expected):
    report = jf.analyze_runs([suite(case(attrs=f'time="{text}"'))])
    data = json.loads(jf.render_json(report))
    assert data["tests"][0]["duration_p95_seconds"] == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "-1",
        "nan",
        "inf",
        "abc",
        "1,23",
        "1000000000.1",
        "1." + "0" * (jf.MAX_TIME_CHARS - 1),
    ],
)
def test_invalid_times(text):
    with pytest.raises(ValueError):
        jf.parse_junit_xml(suite(case(attrs=f'time="{text}"')))


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case(attrs=f'time="{n}"')) for n in range(count, 0, -1)]
    assert jf.analyze_runs(runs).tests[0].duration_p95 == Decimal(expected)


def test_ranking_and_deterministic_output():
    bad = "<failure/>"
    first = suite(case("z_pass"), case("b_fail", bad), case("a_fail", bad), case("f"))
    second = suite(
        case("f", bad), case("a_fail", bad), case("b_fail", bad), case("z_pass")
    )
    third = suite(case("f"), case("b_fail", bad))
    report = jf.analyze_runs([first, second, third])
    assert [r.test_id for r in report.tests] == ["f", "b_fail", "a_fail", "z_pass"]
    assert jf.render_json(report) == jf.render_json(
        jf.analyze_runs((first, second, third))
    )
    assert "| 1 | f | flaky | 2/5 | 1 | 2 | 0 | 2/3 | - |" in jf.render_markdown(
        report
    )
    row = json.loads(jf.render_json(report))["tests"][0]
    assert (row["rank"], row["pass_rate"], row["duration_p95_seconds"]) == (
        1,
        "2/3",
        None,
    )


def test_markdown_escaping():
    report = jf.analyze_runs([suite(case("a|b&#10;&lt;c&gt;"))])
    assert "a\\|b &lt;c&gt;" in jf.render_markdown(report)


@pytest.mark.parametrize("render", [jf.render_json, jf.render_markdown])
@pytest.mark.parametrize("value", [None, {}, "report"])
def test_render_type_errors(render, value):
    with pytest.raises(TypeError):
        render(value)


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"test_id": 1}, TypeError),
        ({"test_id": " "}, ValueError),
        ({"status": None}, TypeError),
        ({"status": "other"}, ValueError),
        ({"unstable": 1}, TypeError),
        ({"duration": 1.0}, TypeError),
        ({"duration": Decimal("-1")}, ValueError),
        ({"duration": Decimal("NaN")}, ValueError),
        ({"duration": jf.MAX_DURATION_SECONDS + 1}, ValueError),
    ],
)
def test_case_result_validation(changes, error):
    with pytest.raises(error):
        jf.CaseResult(**{"test_id": "t", "status": jf.PASSED, **changes})


def record(**changes):
    fields = {
        "test_id": "t",
        "classification": jf.STABLE_PASS,
        "passed": 1,
        "failed": 0,
        "skipped": 0,
        "flakiness": Fraction(0),
        "duration_p95": None,
    }
    return jf.TestRecord(**{**fields, **changes})


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"test_id": ""}, ValueError),
        ({"classification": 1}, TypeError),
        ({"classification": "x"}, ValueError),
        ({"passed": True}, TypeError),
        ({"failed": -1}, ValueError),
        ({"skipped": 1.0}, TypeError),
        ({"passed": 0}, ValueError),
        ({"failed": 1}, ValueError),
        ({"flakiness": 0}, TypeError),
        ({"flakiness": Fraction(-1)}, ValueError),
        ({"classification": jf.FLAKY, "flakiness": Fraction(2)}, ValueError),
        ({"classification": jf.FLAKY}, ValueError),
        ({"classification": jf.STABLE_FAIL}, ValueError),
        ({"classification": jf.NEWLY_REGRESSED}, ValueError),
        ({"duration_p95": "1"}, TypeError),
    ],
)
def test_record_validation(changes, error):
    with pytest.raises(error):
        record(**changes)


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (("1", (), ()), TypeError),
        ((0, (), ()), ValueError),
        ((jf.MAX_RUNS + 1, (), ()), ValueError),
        ((1, [], ()), TypeError),
        ((1, ("t",), ()), TypeError),
        ((1, (), []), TypeError),
        ((1, (), (1,)), TypeError),
        ((1, (), ("",)), ValueError),
        ((1, (), ("b", "a")), ValueError),
        ((1, (record(),), ("t",)), ValueError),
        ((1, (record(passed=2),), ()), ValueError),
        ((1, (record(test_id="b"), record(test_id="a")), ()), ValueError),
    ],
)
def test_report_validation(args, error):
    with pytest.raises(error):
        jf.FlakinessReport(*args)
