from __future__ import annotations

import json
from fractions import Fraction

import pytest

from repo_ready.junit_flakiness_d27n2_105 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    TestOutcome,
    classify_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)


def _suite(*cases: str, prolog: str = "", declaration: bool = True) -> str:
    decl = '<?xml version="1.0" encoding="UTF-8"?>\n' if declaration else ""
    return (
        decl
        + f"{prolog}"
        "<testsuites><testsuite name='s'>"
        + "".join(cases)
        + "</testsuite></testsuites>"
    )


def _pass(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="m" name="{name}" time="{time}"/>'


def _fail(name: str, time: str = "1.0") -> str:
    return (
        f'<testcase classname="m" name="{name}" time="{time}">'
        '<failure message="boom">secret-token-123</failure></testcase>'
    )


def _skip(name: str) -> str:
    return f'<testcase classname="m" name="{name}" time="0"><skipped/></testcase>'


def _run(*cases: str):
    return parse_junit_run(_suite(*cases))


def _by_id(report):
    return {t.identifier: t for t in report.tests}


# --- C1: parsing and fail-closed entity rejection -------------------------

def test_parse_counts_pass_fail_skip_with_durations():
    outcomes = _run(_pass("a", "0.5"), _fail("b", "2"), _skip("c"))
    assert outcomes == (
        TestOutcome("m.a", "passed", 0.5),
        TestOutcome("m.b", "failed", 2.0),
        TestOutcome("m.c", "skipped", 0.0),
    )


def test_doctype_utf8_is_refused():
    doc = _suite(_pass("a"), prolog='<!DOCTYPE r [<!ENTITY e "x">]>')
    with pytest.raises(ValueError, match="DOCTYPE"):
        parse_junit_run(doc.encode("utf-8"))


def test_entity_expansion_payload_is_refused_without_echoing_content():
    doc = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE testsuites [<!ENTITY e "EXPANDED-PAYLOAD">]>'
        "<testsuites><testsuite><testcase name='&e;'/></testsuite></testsuites>"
    )
    with pytest.raises(ValueError) as info:
        parse_junit_run(doc.encode("utf-8"))
    assert "EXPANDED-PAYLOAD" not in str(info.value)


def test_doctype_utf16_with_bom_is_refused():
    doc = _suite(_pass("a"), prolog='<!DOCTYPE r [<!ENTITY e "x">]>', declaration=False)
    with pytest.raises(ValueError, match="DOCTYPE"):
        parse_junit_run(doc.encode("utf-16"))  # encoder writes a BOM


def test_doctype_utf16_without_bom_is_refused():
    doc = _suite(_pass("a"), prolog='<!DOCTYPE r [<!ENTITY e "x">]>', declaration=False)
    raw = doc.encode("utf-16-le")  # no byte order mark
    assert not raw.startswith((b"\xff\xfe", b"\xfe\xff"))
    with pytest.raises(ValueError, match="DOCTYPE"):
        parse_junit_run(raw)


def test_doctype_in_text_input_is_refused():
    doc = _suite(_pass("a"), prolog='<!DOCTYPE r [<!ENTITY e "x">]>')
    with pytest.raises(ValueError, match="DOCTYPE"):
        parse_junit_run(doc)


def test_doctype_after_comment_is_refused():
    doc = _suite(_pass("a"), prolog='<!-- c --><!DOCTYPE r [<!ENTITY e "x">]>')
    with pytest.raises(ValueError, match="DOCTYPE"):
        parse_junit_run(doc.encode("utf-8"))


def test_utf16_without_doctype_still_parses():
    raw = _suite(_pass("a"), declaration=False).encode("utf-16-le")
    assert [o.identifier for o in parse_junit_run(raw)] == ["m.a"]


def test_malformed_xml_is_rejected():
    with pytest.raises(ValueError, match="malformed"):
        parse_junit_run("<testsuites><testcase")


def test_invalid_time_attribute_is_rejected():
    with pytest.raises(ValueError, match="time"):
        parse_junit_run(_suite('<testcase name="a" time="nan"/>'))


def test_non_text_input_is_rejected():
    with pytest.raises(TypeError):
        parse_junit_run(123)  # type: ignore[arg-type]


# --- C2: multi-run transitions, pass rates, p95 ---------------------------

def test_stable_pass_across_runs():
    report = classify_runs([_run(_pass("a")), _run(_pass("a")), _run(_pass("a"))])
    t = _by_id(report)["m.a"]
    assert t.classification == STABLE_PASS
    assert t.pass_rate == Fraction(3, 3)
    assert t.flakiness == Fraction(0)


def test_stable_fail_across_runs():
    report = classify_runs([_run(_fail("a")), _run(_fail("a"))])
    t = _by_id(report)["m.a"]
    assert t.classification == STABLE_FAIL
    assert t.pass_rate == Fraction(0, 2)


def test_newly_regressed_pass_then_fail():
    report = classify_runs([_run(_pass("a")), _run(_pass("a")), _run(_fail("a"))])
    assert _by_id(report)["m.a"].classification == NEWLY_REGRESSED


def test_single_failing_run_is_stable_fail_not_regression():
    report = classify_runs([_run(_fail("a"))])
    assert _by_id(report)["m.a"].classification == STABLE_FAIL


def test_fail_then_pass_is_flaky_not_regression():
    report = classify_runs([_run(_fail("a")), _run(_pass("a"))])
    assert _by_id(report)["m.a"].classification == FLAKY


def test_pass_fail_pass_is_flaky_with_exact_rate_and_flakiness():
    report = classify_runs([_run(_pass("a")), _run(_fail("a")), _run(_pass("a"))])
    t = _by_id(report)["m.a"]
    assert t.classification == FLAKY
    assert t.pass_rate == Fraction(2, 3)
    assert t.flakiness == Fraction(1, 1)  # two transitions over two gaps


def test_recovered_then_failed_again_is_flaky_not_regression():
    runs = [_run(_pass("a")), _run(_fail("a")), _run(_pass("a")), _run(_fail("a"))]
    assert _by_id(classify_runs(runs))["m.a"].classification == FLAKY


def test_test_present_in_only_some_runs_uses_observed_runs():
    report = classify_runs([_run(_pass("a")), _run(_pass("b")), _run(_fail("a"))])
    t = _by_id(report)["m.a"]
    assert t.runs_observed == 2
    assert t.classification == NEWLY_REGRESSED


def test_duration_p95_nearest_rank_over_executed_runs():
    runs = [_run(_pass("a", str(v))) for v in range(1, 21)]  # 1..20 seconds
    t = _by_id(classify_runs(runs))["m.a"]
    assert t.duration_p95 == 19.0  # ceil(0.95 * 20) = 19th smallest


def test_duration_p95_single_sample():
    assert _by_id(classify_runs([_run(_pass("a", "7.5"))]))["m.a"].duration_p95 == 7.5


def test_duplicate_identifier_in_one_run_is_merged_failed_if_any_failed():
    outcomes = parse_junit_run(_suite(_pass("a", "1"), _fail("a", "2")))
    assert outcomes == (TestOutcome("m.a", "failed", 3.0),)


# --- C2/C4: skipped tests -------------------------------------------------

def test_skipped_runs_do_not_count_toward_pass_rate():
    runs = [_run(_pass("a")), _run(_skip("a")), _run(_pass("a"))]
    t = _by_id(classify_runs(runs))["m.a"]
    assert t.classification == STABLE_PASS
    assert t.skipped == 1
    assert t.runs_observed == 3
    assert t.pass_rate == Fraction(2, 2)


def test_skipped_run_does_not_hide_regression():
    runs = [_run(_pass("a")), _run(_skip("a")), _run(_fail("a"))]
    assert _by_id(classify_runs(runs))["m.a"].classification == NEWLY_REGRESSED


def test_test_only_ever_skipped_is_listed_separately():
    report = classify_runs([_run(_skip("a")), _run(_skip("a"))])
    assert report.tests == ()
    assert report.skipped_only == ("m.a",)


# --- C4: empty suites -----------------------------------------------------

def test_empty_testsuites_yields_no_outcomes():
    assert parse_junit_run(_suite()) == ()


def test_whitespace_only_input_yields_no_outcomes():
    assert parse_junit_run("   \n") == ()
    assert parse_junit_run(b"") == ()


def test_empty_runs_produce_empty_report():
    report = classify_runs([(), ()])
    assert report.run_count == 2
    assert report.tests == ()
    assert report.skipped_only == ()


def test_no_runs_produce_empty_report():
    report = classify_runs([])
    assert report.run_count == 0
    assert report.tests == ()


# --- C3: deterministic sorted JSON and Markdown ---------------------------

def _sample_report():
    return classify_runs([
        _run(_pass("steady"), _fail("broken"), _pass("flip"), _skip("off")),
        _run(_pass("steady"), _fail("broken"), _fail("flip"), _skip("off")),
        _run(_pass("steady"), _fail("broken"), _pass("flip"), _skip("off")),
        _run(_pass("steady"), _fail("broken"), _pass("flip"), _skip("off")),
    ])


def test_ranking_orders_by_flakiness_then_failures():
    report = _sample_report()
    assert [t.identifier for t in report.tests] == ["m.flip", "m.broken", "m.steady"]


def test_json_is_sorted_and_deterministic():
    first = to_json(_sample_report())
    assert first == to_json(_sample_report())
    payload = json.loads(first)
    assert payload["skipped_only"] == ["m.off"]
    flip = payload["tests"][0]
    assert list(flip) == sorted(flip)
    assert flip["pass_rate"] == "3/4"
    assert flip["flakiness"] == "2/3"
    assert flip["pass_rate_decimal"] == 0.75


def test_markdown_table_is_ranked_and_deterministic():
    text = to_markdown(_sample_report())
    assert text == to_markdown(_sample_report())
    rows = [line for line in text.splitlines() if line.startswith("| ") and line[2:3].isdigit()]
    assert rows[0].startswith("| 1 | m.flip | flaky | 3/4 | 2/3 |")
    assert rows[1].startswith("| 2 | m.broken | stable_fail |")
    assert rows[2].startswith("| 3 | m.steady | stable_pass |")
    assert "Skipped in every run: m.off" in text


def test_markdown_escapes_pipes_in_identifiers():
    report = classify_runs([[TestOutcome("a|b", "passed")]])
    assert "a\\|b" in to_markdown(report)


def test_secret_failure_text_is_not_rendered():
    text = to_json(classify_runs([_run(_fail("a"))])) + to_markdown(classify_runs([_run(_fail("a"))]))
    assert "secret-token-123" not in text


# --- outcome validation ---------------------------------------------------

@pytest.mark.parametrize(
    "kwargs",
    [
        {"identifier": "", "status": "passed"},
        {"identifier": "a", "status": "bogus"},
        {"identifier": "a", "status": "passed", "duration": -1.0},
        {"identifier": "a", "status": "passed", "duration": float("inf")},
    ],
)
def test_test_outcome_validation(kwargs):
    with pytest.raises(ValueError):
        TestOutcome(**kwargs)
