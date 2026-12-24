"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json

import pytest

from repo_ready.junit_flakiness_m23_d01 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    aggregate_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


def _suite(*cases: str) -> str:
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def _ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"/>'


def _fail(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"><failure message="x">boom</failure></testcase>'


def _err(name: str) -> str:
    return f'<testcase classname="pkg.mod" name="{name}"><error type="E"/></testcase>'


def _skip(name: str) -> str:
    return f'<testcase classname="pkg.mod" name="{name}"><skipped/></testcase>'


def _record(report, name):
    matches = [r for r in report.records if r.identifier == f"pkg.mod.{name}"]
    assert len(matches) == 1
    return matches[0]


# --- parsing -----------------------------------------------------------------


def test_parse_junit_run_statuses_and_durations():
    results = parse_junit_run(_suite(_ok("a", "0.5"), _fail("b", "2"), _err("c"), _skip("d")))
    assert [(r.identifier, r.status, r.duration) for r in results] == [
        ("pkg.mod.a", "passed", 0.5),
        ("pkg.mod.b", "failed", 2.0),
        ("pkg.mod.c", "failed", 0.0),
        ("pkg.mod.d", "skipped", 0.0),
    ]


def test_parse_junit_run_empty_and_whitespace_inputs():
    assert parse_junit_run("") == ()
    assert parse_junit_run("   \n") == ()
    assert parse_junit_run("<testsuites/>") == ()


def test_parse_junit_run_rejects_non_string():
    with pytest.raises(TypeError):
        parse_junit_run(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "payload",
    [
        '<!DOCTYPE testsuites [<!ENTITY x "y">]><testsuites/>',
        '<?xml version="1.0"?>\n<!DOCTYPE testsuites SYSTEM "http://x/y.dtd"><testsuites/>',
        '<!-- c --><!doctype testsuites><testsuites/>',
        '<testsuites><!ENTITY x "boom"><testsuite>&x;</testsuite></testsuites>',
        '<testsuites><testcase name="&lt;x"/></testsuites><!ENTITY a "b">',
    ],
)
def test_parse_junit_run_rejects_entities_and_doctype_fail_closed(payload):
    with pytest.raises(ValueError, match="DOCTYPE or ENTITY"):
        parse_junit_run(payload)


def test_entity_expansion_payload_never_expands():
    payload = '<!DOCTYPE t [<!ENTITY e "EXPANDED">]><testsuites><testsuite><testcase name="&e;"/></testsuite></testsuites>'
    with pytest.raises(ValueError):
        aggregate_runs([_suite(_ok("a")), payload])


def test_malformed_xml_is_rejected_without_content():
    with pytest.raises(ValueError, match="malformed JUnit XML at line 1"):
        parse_junit_run("<testsuites><secret-token")


@pytest.mark.parametrize("raw", ["-1", "nan", "inf", "abc"])
def test_invalid_time_attribute_is_rejected(raw):
    with pytest.raises(ValueError, match="non-negative number"):
        parse_junit_run(_suite(f'<testcase name="a" time="{raw}"/>'))


def test_blank_time_attribute_counts_as_zero():
    results = parse_junit_run(_suite('<testcase name="a" time=" "/>'))
    assert results[0].duration == 0.0


def test_namespaced_testsuites_are_read():
    xml = '<ns:testsuites xmlns:ns="urn:x"><ns:testcase name="a"/></ns:testsuites>'
    assert [r.identifier for r in parse_junit_run(xml)] == ["a"]


# --- classification across runs ----------------------------------------------


def test_stable_pass_and_stable_fail():
    runs = [_suite(_ok("a"), _fail("b")), _suite(_ok("a"), _fail("b"))]
    report = aggregate_runs(runs)
    assert report.run_count == 2
    a, b = _record(report, "a"), _record(report, "b")
    assert a.classification == STABLE_PASS
    assert a.pass_rate == 1.0 and a.flakiness == 0.0
    assert b.classification == STABLE_FAIL
    assert b.pass_rate == 0.0 and b.failed == 2


def test_newly_regressed_is_pass_prefix_then_fail_suffix():
    runs = [_suite(_ok("a")), _suite(_ok("a")), _suite(_fail("a")), _suite(_fail("a"))]
    record = _record(aggregate_runs(runs), "a")
    assert record.classification == NEWLY_REGRESSED
    assert record.runs == 4 and record.passed == 2 and record.failed == 2
    assert record.pass_rate == 0.5
    assert record.flakiness == round(1 / 3, 4)


def test_flaky_alternating_pattern():
    runs = [_suite(_ok("a")), _suite(_fail("a")), _suite(_ok("a")), _suite(_fail("a"))]
    record = _record(aggregate_runs(runs), "a")
    assert record.classification == FLAKY
    assert record.flakiness == 1.0
    assert record.pass_rate == 0.5


def test_fail_then_pass_recovery_is_flaky_not_regression():
    runs = [_suite(_fail("a")), _suite(_ok("a"))]
    assert _record(aggregate_runs(runs), "a").classification == FLAKY


def test_pass_fail_pass_is_flaky():
    runs = [_suite(_ok("a")), _suite(_fail("a")), _suite(_ok("a"))]
    assert _record(aggregate_runs(runs), "a").classification == FLAKY


def test_single_run_has_zero_flakiness():
    record = _record(aggregate_runs([_suite(_fail("a"))]), "a")
    assert record.classification == STABLE_FAIL
    assert record.flakiness == 0.0


def test_p95_uses_nearest_rank_over_executed_runs():
    durations = [str(v) for v in range(1, 21)]  # 1..20 seconds
    runs = [_suite(_ok("a", d)) for d in durations]
    record = _record(aggregate_runs(runs), "a")
    assert record.p95_duration == 19.0  # ceil(0.95 * 20) = 19th value


def test_p95_single_value():
    record = _record(aggregate_runs([_suite(_ok("a", "0.25"))]), "a")
    assert record.p95_duration == 0.25


def test_tests_missing_from_some_runs_are_counted_only_where_present():
    runs = [_suite(_ok("a")), _suite(), _suite(_fail("a"))]
    record = _record(aggregate_runs(runs), "a")
    assert record.runs == 2
    assert record.classification == NEWLY_REGRESSED


# --- skipped tests -----------------------------------------------------------


def test_skipped_runs_are_excluded_from_rate_and_classification():
    runs = [_suite(_ok("a")), _suite(_skip("a")), _suite(_ok("a"))]
    record = _record(aggregate_runs(runs), "a")
    assert record.classification == STABLE_PASS
    assert record.runs == 2
    assert record.skipped == 1
    assert record.pass_rate == 1.0
    assert record.flakiness == 0.0


def test_skip_between_fail_and_pass_does_not_hide_flakiness():
    runs = [_suite(_fail("a")), _suite(_skip("a")), _suite(_ok("a"))]
    record = _record(aggregate_runs(runs), "a")
    assert record.classification == FLAKY
    assert record.runs == 2


def test_always_skipped_test_has_no_rate_or_p95():
    runs = [_suite(_skip("a")), _suite(_skip("a"))]
    record = _record(aggregate_runs(runs), "a")
    assert record.classification == STABLE_PASS
    assert record.runs == 0
    assert record.pass_rate is None
    assert record.p95_duration is None
    assert record.skipped == 2


def test_duplicate_identifier_in_one_run_worst_status_wins():
    runs = [_suite(_ok("a", "1"), _fail("a", "2"))]
    record = _record(aggregate_runs(runs), "a")
    assert record.classification == STABLE_FAIL
    assert record.p95_duration == 3.0


def test_duplicate_skip_and_pass_in_one_run_counts_as_pass():
    runs = [_suite(_skip("a"), _ok("a"))]
    record = _record(aggregate_runs(runs), "a")
    assert record.runs == 1 and record.passed == 1 and record.skipped == 0


# --- empty suites and empty input --------------------------------------------


def test_empty_suites_produce_empty_report():
    report = aggregate_runs(["<testsuites/>", "", _suite()])
    assert report.run_count == 3
    assert report.records == ()
    assert "_No test results found._" in report_to_markdown(report)


def test_no_runs_produces_empty_report():
    report = aggregate_runs([])
    assert report.run_count == 0 and report.records == ()


def test_aggregate_rejects_non_string_run():
    with pytest.raises(TypeError):
        aggregate_runs([_suite(), 42])  # type: ignore[list-item]


def test_aggregate_propagates_entity_rejection():
    with pytest.raises(ValueError):
        aggregate_runs(['<!DOCTYPE t [<!ENTITY e "x">]><testsuites/>'])


# --- ranking and rendering ---------------------------------------------------


def test_records_ranked_by_flakiness_then_failures_then_identifier():
    runs = [
        _suite(_fail("z"), _ok("flaky"), _fail("bad"), _ok("calm")),
        _suite(_ok("z"), _fail("flaky"), _fail("bad"), _ok("calm")),
        _suite(_fail("z"), _ok("flaky"), _fail("bad"), _ok("calm")),
    ]
    names = [r.identifier for r in aggregate_runs(runs).records]
    assert names == ["pkg.mod.z", "pkg.mod.flaky", "pkg.mod.bad", "pkg.mod.calm"]


def test_json_is_sorted_and_deterministic():
    runs = [_suite(_ok("a"), _fail("b")), _suite(_fail("a"), _ok("b"))]
    first = report_to_json(aggregate_runs(runs))
    second = report_to_json(aggregate_runs(runs))
    assert first == second
    data = json.loads(first)
    assert data["run_count"] == 2
    assert data["classification_counts"] == {
        "flaky": 1,
        "newly_regressed": 1,
        "stable_fail": 0,
        "stable_pass": 0,
    }
    assert [t["identifier"] for t in data["tests"]] == ["pkg.mod.a", "pkg.mod.b"]
    assert first.endswith("\n")
    assert first.index('"classification_counts"') < first.index('"run_count"')


def test_markdown_table_contents_and_escaping():
    runs = [
        _suite('<testcase classname="p" name="a|b" time="1.5"/>'),
        _suite('<testcase classname="p" name="a|b" time="2.5"><failure/></testcase>'),
    ]
    markdown = report_to_markdown(aggregate_runs(runs))
    assert markdown.startswith("# Flaky test triage\n\nRuns analysed: 2\n")
    assert "| Rank | Test | Classification |" in markdown
    assert "| 1 | p.a\\|b | newly_regressed | 2 | 1 | 1 | 0 | 0.5000 | 1.0000 | 2.500 |" in markdown


def test_markdown_shows_na_for_never_executed_tests():
    markdown = report_to_markdown(aggregate_runs([_suite(_skip("a"))]))
    assert "| 1 | pkg.mod.a | stable_pass | 0 | 0 | 0 | 1 | n/a | 0.0000 | n/a |" in markdown
