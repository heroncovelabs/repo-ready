import json
from fractions import Fraction

import pytest

from repo_ready.junit_flakiness_d26o8a_082 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestExecution,
    classify_reports,
    classify_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _report(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def _ok(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='pkg' name='{name}' time='{time}'/>"


def _fail(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='pkg' name='{name}' time='{time}'><failure/></testcase>"


def _skip(name: str) -> str:
    return f"<testcase classname='pkg' name='{name}'><skipped/></testcase>"


def _by_id(verdicts):
    return {v.test_id: v for v in verdicts}


def test_parse_statuses_durations_and_namespaces():
    xml = (
        "<testsuites xmlns='urn:x'><testsuite><testsuite>"
        "<testcase classname='a' name='p' time='0.5'/>"
        "<testcase classname='a' name='f'><failure message='boom'/></testcase>"
        "<testcase classname='a' name='e'><error/></testcase>"
        "<testcase name='s'><skipped/></testcase>"
        "</testsuite></testsuite></testsuites>"
    )
    assert parse_junit_xml(xml) == [
        TestExecution("a.p", PASSED, 0.5),
        TestExecution("a.f", FAILED, 0.0),
        TestExecution("a.e", FAILED, 0.0),
        TestExecution("s", SKIPPED, 0.0),
    ]


@pytest.mark.parametrize(
    "xml", ["<testsuites/>", "<testsuite tests='0'></testsuite>", _report()]
)
def test_empty_suites_yield_no_executions(xml):
    assert parse_junit_xml(xml) == []
    assert classify_reports([xml, xml]) == []


def test_no_runs_render_empty_outputs():
    payload = json.loads(to_json([]))
    assert payload["tests"] == []
    assert set(payload["summary"].values()) == {0}
    assert to_markdown([]) == "_No executed tests._\n"


@pytest.mark.parametrize(
    "xml",
    [
        '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
        '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
        '<testsuites><!-- <!ENTITY sneaky "x"> --></testsuites>',
        '<!--c--><!DOCTYPE testsuites><testsuites/>',
    ],
)
def test_doctype_and_entity_payloads_are_rejected(xml):
    with pytest.raises(ValueError, match="DOCTYPE or ENTITY"):
        parse_junit_xml(xml)


@pytest.mark.parametrize(
    "xml, message",
    [
        ("", "malformed"),
        ("<testsuites>", "malformed"),
        ("<report/>", "root"),
        (_report(_ok("t", time="soon")), "not a number"),
        (_report(_ok("t", time="-1")), "non-negative"),
        (_report(_ok("t", time="nan")), "finite"),
    ],
)
def test_invalid_reports_raise_value_error(xml, message):
    with pytest.raises(ValueError, match=message):
        parse_junit_xml(xml)


def test_non_string_input_raises_type_error():
    with pytest.raises(TypeError):
        parse_junit_xml(b"<testsuites/>")


def test_multi_run_transitions_classify_each_pattern():
    runs = [
        _report(_ok("stable"), _fail("broken"), _ok("regressed"), _ok("flaky"), _fail("recovered")),
        _report(_ok("stable"), _fail("broken"), _ok("regressed"), _fail("flaky"), _ok("recovered")),
        _report(_ok("stable"), _fail("broken"), _fail("regressed"), _ok("flaky"), _ok("recovered")),
        _report(_ok("stable"), _fail("broken"), _fail("regressed"), _fail("flaky"), _ok("recovered")),
    ]
    verdicts = _by_id(classify_reports(runs))
    assert verdicts["pkg.stable"].classification == STABLE_PASS
    assert verdicts["pkg.broken"].classification == STABLE_FAIL
    assert verdicts["pkg.regressed"].classification == NEWLY_REGRESSED
    assert verdicts["pkg.flaky"].classification == FLAKY
    assert verdicts["pkg.recovered"].classification == FLAKY

    assert verdicts["pkg.flaky"].flips == 3
    assert verdicts["pkg.regressed"].flips == 1
    assert verdicts["pkg.regressed"].pass_rate == Fraction(1, 2)
    assert verdicts["pkg.recovered"].pass_rate == Fraction(3, 4)


def test_single_failure_after_passes_is_newly_regressed():
    runs = [_report(_ok("t")), _report(_ok("t")), _report(_fail("t"))]
    (verdict,) = classify_reports(runs)
    assert verdict.classification == NEWLY_REGRESSED
    assert verdict.pass_rate == Fraction(2, 3)


def test_skipped_runs_are_excluded_from_classification():
    runs = [_report(_ok("t"), _skip("only_skipped")), _report(_skip("t")), _report(_ok("t"))]
    (verdict,) = classify_reports(runs)
    assert verdict.test_id == "pkg.t"
    assert verdict.classification == STABLE_PASS
    assert (verdict.passes, verdict.failures, verdict.skips) == (2, 0, 1)
    assert verdict.pass_rate == Fraction(1)


def test_skip_between_pass_and_fail_still_regresses():
    runs = [_report(_ok("t")), _report(_skip("t")), _report(_fail("t"))]
    (verdict,) = classify_reports(runs)
    assert verdict.classification == NEWLY_REGRESSED


def test_tests_missing_from_some_runs_use_present_runs():
    runs = [_report(_ok("a")), _report(_ok("a"), _fail("b")), _report(_fail("b"))]
    verdicts = _by_id(classify_reports(runs))
    assert verdicts["pkg.a"].executions == 2
    assert verdicts["pkg.b"].classification == STABLE_FAIL


def test_duration_p95_uses_nearest_rank():
    runs = [[TestExecution("t", PASSED, float(i))] for i in range(1, 21)]
    (verdict,) = classify_runs(runs)
    assert verdict.duration_p95 == 19.0

    runs = [[TestExecution("t", PASSED, d)] for d in (3.0, 1.0, 2.0)]
    assert classify_runs(runs)[0].duration_p95 == 3.0


def test_ranking_by_flips_then_failures_then_id():
    runs = [
        _report(_ok("b"), _fail("c"), _ok("a"), _ok("z"), _fail("d")),
        _report(_fail("b"), _fail("c"), _fail("a"), _ok("z"), _fail("d")),
        _report(_ok("b"), _fail("c"), _ok("a"), _ok("z"), _ok("d")),
    ]
    ids = [v.test_id for v in classify_reports(runs)]
    assert ids == ["pkg.a", "pkg.b", "pkg.d", "pkg.c", "pkg.z"]


def test_json_output_is_deterministic_and_sorted():
    runs = [_report(_ok("b"), _fail("a")), _report(_fail("b"), _fail("a"))]
    verdicts = classify_reports(runs)
    text = to_json(verdicts)
    assert text == to_json(list(reversed(verdicts)))
    payload = json.loads(text)
    assert payload["summary"] == {
        FLAKY: 0,
        NEWLY_REGRESSED: 1,
        STABLE_FAIL: 1,
        STABLE_PASS: 0,
    }
    assert payload["tests"][0] == {
        "classification": NEWLY_REGRESSED,
        "duration_p95": 1.0,
        "failures": 1,
        "flips": 1,
        "pass_rate": "1/2",
        "passes": 1,
        "skips": 0,
        "test_id": "pkg.b",
    }
    assert text == json.dumps(payload, indent=2, sort_keys=True) + "\n"


def test_markdown_table_ranks_and_escapes():
    runs = [
        _report(_ok("x|y", time="0.25"), _ok("q")),
        _report(_fail("x|y", time="0.5"), _ok("q")),
    ]
    assert to_markdown(classify_reports(runs)) == (
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |\n"
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
        "| 1 | pkg.x\\|y | newly_regressed | 1/2 | 1 | 1 | 0.500 |\n"
        "| 2 | pkg.q | stable_pass | 2/2 | 0 | 0 | 1.000 |\n"
    )
