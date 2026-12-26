import json
from fractions import Fraction

import pytest

from repo_ready.junit_flakiness_d26o8b_031 import (
    JUnitParseError,
    analyze_runs,
    main,
    parse_junit_xml,
    render_json,
    render_markdown,
)

def report(*cases: str) -> str:
    return '<testsuite name="suite">' + "".join(cases) + "</testsuite>"

def case(name: str, marker: str = "", time: str | None = None) -> str:
    timing = "" if time is None else f' time="{time}"'
    return f'<testcase name="{name}"{timing}>{marker}</testcase>'

def test_ordered_transitions_and_exact_pass_rates() -> None:
    rows = analyze_runs([
        report(case("always", time="0.1"), case("broken", "<error/>"),
               case("mixed", time="0.5"), case("regression", time="1")),
        report(case("always", time="0.2"), case("broken", "<failure/>"),
               case("mixed", "<failure/>", "3"), case("regression", time="2")),
        report(case("always"), case("broken", "<failure/>"),
               case("mixed", time="1"), case("regression", "<failure/>", "4")),
    ])

    assert [row.name for row in rows] == ["mixed", "broken", "regression", "always"]
    by_name = {row.name: row for row in rows}
    assert by_name["always"].classification == "stable_pass"
    assert by_name["always"].pass_rate == 1
    assert by_name["broken"].classification == "stable_fail"
    assert by_name["broken"].pass_rate == 0
    assert by_name["mixed"].classification == "flaky"
    assert by_name["mixed"].pass_rate == Fraction(2, 3)
    assert by_name["mixed"].duration_p95 == 3
    assert by_name["regression"].classification == "newly_regressed"
    assert by_name["regression"].pass_rate == Fraction(2, 3)
    assert by_name["regression"].duration_p95 == 4
    assert analyze_runs([
        report(case("t")), report(case("t", "<failure/>")),
        report(case("t", "<failure/>")),
    ])[0].classification == "flaky"

def test_skipped_and_missing_runs_do_not_hide_latest_transition() -> None:
    rows = analyze_runs([
        report(case("t"), case("never", "<skipped/>")),
        report(case("t", "<skipped/>", "99")),
        "<testsuites/>",
        report(case("t", "<error/>", "1.25")),
        report(case("t", "<skipped/>")),
    ])
    assert len(rows) == 1
    row = rows[0]
    assert (row.name, row.classification) == ("t", "newly_regressed")
    assert (row.passes, row.failures, row.skips) == (1, 1, 2)
    assert row.pass_rate == Fraction(1, 2)
    assert row.duration_p95 == 1.25

def test_nearest_rank_percentile_and_duplicate_handling() -> None:
    runs = [
        report(case("timed", time=str(i)), case("untimed"))
        for i in range(1, 20)
    ]
    runs.append(report(
        case("timed", "<failure/>", "20"),
        case("timed", time="21"),
        case("timed", "<skipped/>", "500"),
    ))
    timed, untimed = analyze_runs(runs)
    assert (timed.passes, timed.failures, timed.skips) == (19, 1, 0)
    assert timed.duration_p95 == 19
    assert untimed.duration_p95 is None
    assert analyze_runs([runs[-1]])[0].duration_p95 == 21

def test_nested_suites_namespace_and_class_identity() -> None:
    xml = """<testsuites xmlns="urn:junit">
      <testsuite name="outer">
        <testcase name="same"/>
        <testsuite name="inner">
          <testcase name="same"><failure/></testcase>
          <testcase classname="Explicit" name="A &amp; B"/>
        </testsuite>
      </testsuite>
    </testsuites>"""
    rows = parse_junit_xml(xml)
    assert [(r.classname, r.name, r.outcome) for r in rows] == [
        ("outer", "same", "pass"),
        ("inner", "same", "fail"),
        ("Explicit", "A & B", "pass"),
    ]
    assert len(analyze_runs([xml])) == 3

def test_empty_suites_and_no_runs() -> None:
    for reports in ([], ["<testsuite/>"], ["<testsuites><testsuite/></testsuites>"]):
        rows = analyze_runs(reports)
        assert rows == []
        assert render_json(rows) == "[]\n"
        assert len(render_markdown(rows).splitlines()) == 2

@pytest.mark.parametrize("xml", [
    "<!DOCTYPE testsuite><testsuite/>",
    '<!DOCTYPE testsuite [<!ENTITY sample "text">]>'
    '<testsuite><testcase name="&sample;"/></testsuite>',
    '<!DOCTYPE testsuite SYSTEM "example.dtd"><testsuite/>',
    "<!DOCTYPE testsuite><testsuite/>".encode("utf-16"),
])
def test_rejects_declarations(xml: str | bytes) -> None:
    with pytest.raises(JUnitParseError, match="DOCTYPE"):
        parse_junit_xml(xml)

def test_rejects_undeclared_entity_but_allows_literal_declaration_text() -> None:
    with pytest.raises(JUnitParseError):
        parse_junit_xml('<testsuite><testcase name="&unknown;"/></testsuite>')
    xml = (
        "<testsuite><!-- <!DOCTYPE example> -->"
        '<testcase name="plain"><system-out><![CDATA[<!ENTITY text>]]>'
        "</system-out></testcase></testsuite>"
    )
    assert parse_junit_xml(xml)[0].name == "plain"

@pytest.mark.parametrize("xml", [
    "<testsuite>",
    "<unrelated/>",
    "<testsuite><testcase/></testsuite>",
    report(case("invalid", time="NaN")),
    report(case("invalid", time="inf")),
    report(case("invalid", time="-1")),
])
def test_rejects_invalid_reports(xml: str) -> None:
    with pytest.raises(JUnitParseError):
        parse_junit_xml(xml)

def test_renderers_rank_rows_and_escape_cells_deterministically() -> None:
    rows = analyze_runs([
        report(case("z", "<failure/>"), case("a", "<error/>"),
               case("trace|&lt;x&gt;", "<failure/>")),
        report(case("z", "<failure/>"), case("trace|&lt;x&gt;")),
        report(case("trace|&lt;x&gt;")),
    ])
    json_text = render_json(reversed(rows))
    markdown = render_markdown(reversed(rows))
    assert json_text == render_json(rows)
    assert markdown == render_markdown(rows)
    records = json.loads(json_text)
    assert [record["name"] for record in records] == ["trace|<x>", "z", "a"]
    assert records[0]["pass_rate"] == 2 / 3
    assert records[0]["pass_rate_exact"] == "2/3"
    assert records[0]["duration_p95"] is None
    assert list(records[0]) == sorted(records[0])
    assert markdown.splitlines()[2].startswith(
        "| suite | trace&#124;&#60;x&#62; | flaky |"
    )
    assert "| 2/3 |" in markdown.splitlines()[2]
    assert "| z | stable_fail |" in markdown.splitlines()[3]

def test_main_reads_reports_in_argument_order(tmp_path, capsys) -> None:
    old = tmp_path / "z.xml"
    new = tmp_path / "a.xml"
    old.write_text(report(case("t")), encoding="utf-8")
    new.write_text(report(case("t", "<failure/>")), encoding="utf-8")

    assert main([str(old), str(new)]) == 0
    records = json.loads(capsys.readouterr().out)
    assert records[0]["classification"] == "newly_regressed"

    assert main(["--format", "markdown", str(new), str(old)]) == 0
    assert "| t | flaky |" in capsys.readouterr().out
