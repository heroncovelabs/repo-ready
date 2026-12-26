import json
from fractions import Fraction

import pytest

from repo_ready.junit_flakiness_d26o8b_143 import (
    analyze_runs,
    main,
    parse_junit_xml,
    render_json,
    render_markdown,
)

def _suite(*cases):
    return "<testsuite name='unit'>" + "".join(cases) + "</testsuite>"

def _case(name, marker=None, time=None):
    duration = "" if time is None else f" time='{time}'"
    body = "" if marker is None else f"<{marker}/>"
    return f"<testcase classname='Example' name='{name}'{duration}>{body}</testcase>"

def test_ordered_runs_cover_all_classifications():
    runs = [
        _suite(_case("pass", time=1), _case("fail", "failure"), _case("flip", time=2),
               _case("regressed", time=1)),
        _suite(_case("pass", time=3), _case("fail", "error"), _case("flip", "failure", 5),
               _case("regressed", time=2)),
        _suite(_case("flip", time=4), _case("regressed", "failure", 7)),
    ]
    rows = {row.name: row for row in analyze_runs(runs)}
    assert {name: row.classification for name, row in rows.items()} == {
        "pass": "stable_pass",
        "fail": "stable_fail",
        "flip": "flaky",
        "regressed": "newly_regressed",
    }
    assert rows["flip"].pass_rate == 2 / 3
    assert rows["flip"].pass_rate_exact == Fraction(2, 3)
    assert rows["flip"].duration_p95 == 5
    assert rows["fail"].duration_p95 is None

    reversed_rows = {row.name: row for row in analyze_runs(reversed(runs))}
    assert reversed_rows["regressed"].classification == "flaky"
    assert reversed_rows["regressed"].pass_rate_exact == Fraction(2, 3)

def test_skips_and_missing_results_do_not_break_execution_history():
    runs = [
        _suite(_case("a", time=1), _case("only_skipped", "skipped", 20)),
        _suite(_case("a", "skipped", 99)),
        "<testsuites/>",
        _suite(_case("a", "failure", 2)),
        _suite(_case("a", "skipped")),
        "<testsuite/>",
    ]
    (row,) = analyze_runs(runs)
    assert row.name == "a"
    assert row.classification == "newly_regressed"
    assert (row.passes, row.failures, row.skipped) == (1, 1, 2)
    assert row.pass_rate_exact == Fraction(1, 2)
    assert row.duration_p95 == 2

def test_empty_and_nested_namespaced_suites():
    assert analyze_runs(["<testsuites/>", "<testsuite/>", "<testsuites><testsuite/></testsuites>"]) == []
    assert analyze_runs([]) == []
    rows = parse_junit_xml(
        '<testsuites xmlns="urn:junit"><testsuite name="Outer">'
        '<testsuite name="Inner"><testcase name="nested" time="0.25"/>'
        '</testsuite><testcase classname="Explicit" name="outer"><error/></testcase>'
        '</testsuite></testsuites>'
    )
    assert {(row.classname, row.name, row.outcome, row.duration) for row in rows} == {
        ("Inner", "nested", "pass", 0.25),
        ("Explicit", "outer", "fail", None),
    }

@pytest.mark.parametrize(
    "xml",
    [
        "<!DOCTYPE testsuite><testsuite/>",
        '<!DOCTYPE testsuite [<!ENTITY label "example">]>'
        '<testsuite name="&label;"/>',
        '<!DOCTYPE testsuite SYSTEM "urn:example:untrusted"><testsuite/>',
        '<!DOCTYPE testsuite [<!ENTITY label "example">]><testsuite/>'.encode("utf-16"),
    ],
)
def test_rejects_doctype_and_entity_declarations(xml):
    with pytest.raises(ValueError, match="DOCTYPE or ENTITY"):
        parse_junit_xml(xml)

def test_declaration_like_text_is_not_a_declaration():
    (case,) = parse_junit_xml(
        '<!-- <!DOCTYPE testsuite> -->'
        '<testsuite><testcase name="a &amp; b">'
        '<system-out><![CDATA[<!ENTITY label "example">]]></system-out>'
        '</testcase></testsuite>'
    )
    assert case.name == "a & b"

@pytest.mark.parametrize("xml", ["<testsuite>", "<other/>", "<testsuite><testcase/></testsuite>"])
def test_invalid_reports_raise(xml):
    with pytest.raises(ValueError):
        parse_junit_xml(xml)

def test_duplicate_cases_count_once_per_run_and_order_is_irrelevant():
    cases = (_case("a", time=3), _case("a", "error", 1), _case("a", "skipped", 100))
    following_run = _suite(_case("a", time=2))
    summaries = analyze_runs([_suite(*cases), following_run])
    assert summaries == analyze_runs([_suite(*reversed(cases)), following_run])
    (row,) = summaries
    assert row.classification == "flaky"
    assert (row.passes, row.failures, row.skipped) == (1, 1, 0)
    assert row.duration_p95 == 3

def test_p95_uses_nearest_rank_not_max_or_interpolation():
    (row,) = analyze_runs(_suite(_case("a", time=seconds)) for seconds in range(1, 21))
    assert row.duration_p95 == 19

@pytest.mark.parametrize("duration", [None, "bad", "NaN", "inf", "-1"])
def test_missing_or_invalid_duration_does_not_count_as_zero(duration):
    (row,) = analyze_runs([_suite(_case("a", time=duration))])
    assert row.duration_p95 is None

def test_report_order_is_flaky_first_then_failure_count_then_identity():
    summaries = analyze_runs([
        _suite(_case("a", "failure"), _case("b", "failure"),
               _case("c", "failure"), _case("d", "failure"), _case("e")),
        _suite(_case("a"), _case("b", "failure"),
               _case("c", "failure"), _case("d"), _case("e")),
        _suite(_case("a"), _case("b", "failure"), _case("c")),
    ])
    expected_order = ["c", "a", "d", "b", "e"]
    report = render_json(reversed(summaries))
    rows = json.loads(report)
    assert [row["name"] for row in rows] == expected_order
    assert rows[0]["pass_rate_exact"] == "1/3"
    assert rows[0]["pass_rate"] == 1 / 3
    assert list(rows[0]) == sorted(rows[0])
    assert report == render_json(summaries)
    markdown = render_markdown(reversed(summaries))
    assert [line.split("|")[2].strip() for line in markdown.splitlines()[2:]] == expected_order
    assert markdown == render_markdown(summaries)

def test_markdown_escapes_test_identifiers_without_creating_extra_cells():
    summaries = analyze_runs([
        "<testsuite><testcase classname='a|b' name='&lt;tag&gt;&#10;`x`'/></testsuite>",
    ])
    row = render_markdown(summaries).splitlines()[2]
    assert row.count("|") == 9
    assert "a&#124;b" in row
    assert "&#60;tag&#62; &#96;x&#96;" in row

def test_empty_reports_have_no_data_rows():
    assert json.loads(render_json([])) == []
    assert len(render_markdown([]).splitlines()) == 2

def test_cli_renders_ordered_files(tmp_path, capsys):
    first = tmp_path / "first.xml"
    second = tmp_path / "second.xml"
    first.write_text(_suite(_case("a")), encoding="utf-8")
    second.write_text(_suite(_case("a", "error")), encoding="utf-8")
    assert main(["--format", "markdown", str(first), str(second)]) == 0
    assert "| newly_regressed | 1 | 1 | 0 | 1/2 |" in capsys.readouterr().out
