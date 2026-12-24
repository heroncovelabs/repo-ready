import json

import pytest

from repo_ready.junit_flakiness_m23_b01 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    to_json,
    to_markdown,
)


def _run(*cases: str) -> str:
    """Build a JUnit document from (name, status, time) strings like 'a:p:0.5'."""
    parts = []
    for case in cases:
        name, status, time = case.split(":")
        body = {
            "p": "",
            "f": '<failure message="boom">trace</failure>',
            "e": '<error message="boom"/>',
            "s": "<skipped/>",
        }[status]
        parts.append(f'<testcase classname="mod" name="{name}" time="{time}">{body}</testcase>')
    return "<testsuites><testsuite name=\"s\">" + "".join(parts) + "</testsuite></testsuites>"


def _by_id(results):
    return {item.identifier: item for item in results}


def test_stable_pass_and_stable_fail_across_runs():
    runs = [_run("ok:p:1", "bad:f:1"), _run("ok:p:1", "bad:f:1")]
    result = _by_id(analyze_runs(runs))
    assert result["mod.ok"].classification == STABLE_PASS
    assert result["mod.ok"].pass_rate == 1.0
    assert result["mod.bad"].classification == STABLE_FAIL
    assert result["mod.bad"].pass_rate == 0.0
    assert result["mod.bad"].flakiness == 0.0


def test_flaky_when_outcomes_alternate():
    runs = [_run("t:p:1"), _run("t:f:1"), _run("t:p:1"), _run("t:f:1")]
    (item,) = analyze_runs(runs)
    assert item.classification == FLAKY
    assert item.executions == 4
    assert item.passed == 2
    assert item.failed == 2
    assert item.pass_rate == 0.5
    assert item.flakiness == 1.0


def test_newly_regressed_when_passing_history_turns_to_failure():
    runs = [_run("t:p:1"), _run("t:p:1"), _run("t:f:1"), _run("t:f:1")]
    (item,) = analyze_runs(runs)
    assert item.classification == NEWLY_REGRESSED
    assert item.pass_rate == 0.5
    assert item.flakiness == pytest.approx(1 / 3)


def test_recovery_from_failure_is_flaky_not_regression():
    runs = [_run("t:f:1"), _run("t:p:1")]
    (item,) = analyze_runs(runs)
    assert item.classification == FLAKY


def test_single_failing_run_is_stable_fail():
    (item,) = analyze_runs([_run("t:f:1")])
    assert item.classification == STABLE_FAIL
    assert item.executions == 1


def test_skipped_runs_are_ignored_for_rates_and_classification():
    runs = [_run("t:p:1"), _run("t:s:0"), _run("t:p:1"), _run("t:s:0")]
    (item,) = analyze_runs(runs)
    assert item.classification == STABLE_PASS
    assert item.skipped == 2
    assert item.executions == 2
    assert item.pass_rate == 1.0


def test_skipped_only_test_counts_as_stable_pass_without_rate():
    (item,) = analyze_runs([_run("t:s:0"), _run("t:s:0")])
    assert item.classification == STABLE_PASS
    assert item.executions == 0
    assert item.pass_rate is None
    assert item.flakiness == 0.0


def test_skipped_between_failure_and_pass_still_flaky():
    runs = [_run("t:f:1"), _run("t:s:0"), _run("t:p:1")]
    (item,) = analyze_runs(runs)
    assert item.classification == FLAKY


def test_error_element_counts_as_failure():
    (item,) = analyze_runs([_run("t:e:1"), _run("t:p:1")])
    assert item.failed == 1
    assert item.classification == FLAKY


def test_empty_suites_and_empty_input():
    assert analyze_runs([]) == ()
    assert analyze_runs(["<testsuites/>"]) == ()
    assert analyze_runs(["<testsuites><testsuite name='x'/></testsuites>", "  "]) == ()


def test_test_missing_from_some_runs_uses_only_its_runs():
    runs = [_run("a:f:1"), _run("b:p:1"), _run("a:f:1")]
    result = _by_id(analyze_runs(runs))
    assert result["mod.a"].executions == 2
    assert result["mod.a"].classification == STABLE_FAIL
    assert result["mod.b"].classification == STABLE_PASS


def test_duration_p95_nearest_rank():
    runs = [_run(f"t:p:{value}") for value in range(1, 21)]
    (item,) = analyze_runs(runs)
    assert item.duration_p95 == 19.0


def test_duration_p95_single_and_invalid_times_ignored():
    xml = (
        "<testsuites><testsuite>"
        '<testcase name="t" time="2.5"/>'
        '<testcase name="u" time="oops"/>'
        "</testsuite></testsuites>"
    )
    result = _by_id(analyze_runs([xml]))
    assert result["t"].duration_p95 == 2.5
    assert result["u"].duration_p95 is None


def test_negative_and_nan_times_are_ignored():
    xml = (
        "<testsuites><testsuite>"
        '<testcase name="t" time="-1"/>'
        '<testcase name="u" time="nan"/>'
        "</testsuite></testsuites>"
    )
    result = _by_id(analyze_runs([xml]))
    assert result["t"].duration_p95 is None
    assert result["u"].duration_p95 is None


def test_duplicate_case_in_one_run_fails_if_any_failed():
    xml = (
        "<testsuites><testsuite>"
        '<testcase name="t" time="1"/>'
        '<testcase name="t" time="1"><failure/></testcase>'
        "</testsuite></testsuites>"
    )
    (item,) = analyze_runs([xml])
    assert item.executions == 1
    assert item.failed == 1


def test_ranking_by_flakiness_then_failures_then_identifier():
    runs = [
        _run("flaky:p:1", "bad:f:1", "calm:p:1"),
        _run("flaky:f:1", "bad:f:1", "calm:p:1"),
        _run("flaky:p:1", "bad:f:1", "calm:p:1"),
    ]
    order = [item.identifier for item in analyze_runs(runs)]
    assert order == ["mod.flaky", "mod.bad", "mod.calm"]


def test_ranking_tie_breaks_on_identifier():
    runs = [_run("b:f:1", "a:f:1")]
    order = [item.identifier for item in analyze_runs(runs)]
    assert order == ["mod.a", "mod.b"]


def test_json_is_deterministic_and_sorted():
    runs = [_run("t:p:1", "u:f:2"), _run("t:f:1", "u:f:2")]
    first = to_json(analyze_runs(runs))
    second = to_json(analyze_runs(runs))
    assert first == second
    payload = json.loads(first)
    assert [test["identifier"] for test in payload["tests"]] == ["mod.t", "mod.u"]
    assert list(payload["tests"][0]) == sorted(payload["tests"][0])
    assert first.endswith("\n")


def test_json_empty_results():
    assert json.loads(to_json([])) == {"tests": []}


def test_markdown_table_contents_and_escaping():
    runs = [_run("a|b:p:1"), _run("a|b:f:1")]
    text = to_markdown(analyze_runs(runs))
    lines = text.splitlines()
    assert lines[0].startswith("| Rank | Test |")
    assert lines[2].startswith("| 1 | mod.a\\|b | newly_regressed | 2 | 1 | 1 | 0 | 0.5000 | 1.000 | 1.0000 |")


def test_markdown_empty_results_has_header_only():
    assert len(to_markdown([]).splitlines()) == 2


def test_entity_declarations_are_rejected_fail_closed():
    payload = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE testsuites [<!ENTITY x "boom">]>'
        "<testsuites><testsuite><testcase name=\"&x;\"/></testsuite></testsuites>"
    )
    with pytest.raises(ValueError):
        analyze_runs([_run("t:p:1"), payload])


def test_doctype_without_entities_is_rejected():
    with pytest.raises(ValueError):
        analyze_runs(["<!DOCTYPE testsuites><testsuites/>"])


def test_malformed_xml_raises_value_error():
    with pytest.raises(ValueError):
        analyze_runs(["<testsuites><testsuite>"])


def test_type_errors_for_bad_inputs():
    with pytest.raises(TypeError):
        analyze_runs("<testsuites/>")
    with pytest.raises(TypeError):
        analyze_runs([None])
