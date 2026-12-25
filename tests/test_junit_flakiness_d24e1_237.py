import json

import pytest

from repo_ready.junit_flakiness_d24e1_237 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    classify_runs,
    parse_junit_cases,
    report_to_json,
    report_to_markdown,
)


def _case(name, status="pass", time=None, classname="suite"):
    attrs = f' classname="{classname}" name="{name}"'
    if time is not None:
        attrs += f' time="{time}"'
    if status == "pass":
        return f"<testcase{attrs}/>"
    if status == "skip":
        return f"<testcase{attrs}><skipped/></testcase>"
    return f"<testcase{attrs}><failure message=\"boom\">trace</failure></testcase>"


def _run(*cases):
    return '<?xml version="1.0"?><testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def _by_id(report):
    return {test.identifier: test for test in report.tests}


# --- parse_junit_cases -----------------------------------------------------


def test_parse_reads_outcomes_and_durations():
    cases = parse_junit_cases(
        _run(_case("a", time="0.5"), _case("b", "fail", time="1.25"), _case("c", "skip"))
    )
    assert [(c.identifier, c.status, c.duration) for c in cases] == [
        ("suite.a", "passed", 0.5),
        ("suite.b", "failed", 1.25),
        ("suite.c", "skipped", 0.0),
    ]


def test_parse_error_element_counts_as_failure_and_unnamed_case():
    xml = '<testsuite><testcase><error message="x"/></testcase></testsuite>'
    (case,) = parse_junit_cases(xml)
    assert case.identifier == "<unnamed>"
    assert case.status == "failed"


def test_parse_ignores_namespaces():
    xml = '<ns:testsuites xmlns:ns="urn:x"><ns:testcase name="a"><ns:failure/></ns:testcase></ns:testsuites>'
    (case,) = parse_junit_cases(xml)
    assert case.status == "failed"


@pytest.mark.parametrize("text", ["", "   \n\t", "\ufeff"])
def test_parse_empty_input_yields_no_cases(text):
    assert parse_junit_cases(text) == ()


def test_parse_empty_suites_yield_no_cases():
    assert parse_junit_cases('<testsuites><testsuite name="s"/></testsuites>') == ()
    assert parse_junit_cases("<testsuites/>") == ()


def test_parse_rejects_doctype_without_echoing_content():
    xml = '<?xml version="1.0"?>\n<!DOCTYPE testsuites [<!ENTITY secret "hunter2">]>\n<testsuites/>'
    with pytest.raises(ValueError, match="DOCTYPE or ENTITY") as info:
        parse_junit_cases(xml)
    assert "hunter2" not in str(info.value)


def test_parse_rejects_doctype_after_comment():
    xml = "<!-- hi --><!DOCTYPE testsuites><testsuites/>"
    with pytest.raises(ValueError):
        parse_junit_cases(xml)


def test_parse_rejects_entity_declaration_anywhere():
    xml = '<testsuites><!--x--><!ENTITY e "v"><testsuite/></testsuites>'
    with pytest.raises(ValueError):
        parse_junit_cases(xml)


def test_parse_rejects_entity_reference_even_without_declaration():
    xml = '<testsuites><testsuite><testcase name="&xxe;"/></testsuite></testsuites>'
    with pytest.raises(ValueError, match="malformed"):
        parse_junit_cases(xml)


def test_parse_rejects_malformed_xml_with_position():
    with pytest.raises(ValueError, match=r"malformed JUnit XML at line \d+, column \d+"):
        parse_junit_cases("<testsuites><testsuite>")


@pytest.mark.parametrize("bad", ["-1", "nan", "inf", "soon"])
def test_parse_rejects_invalid_time(bad):
    with pytest.raises(ValueError, match="invalid testcase time"):
        parse_junit_cases(_run(_case("a", time=bad)))


def test_parse_blank_time_counts_as_zero():
    (case,) = parse_junit_cases(_run(_case("a", time="  ")))
    assert case.duration == 0.0


@pytest.mark.parametrize("value", [None, b"<testsuites/>", 3])
def test_parse_rejects_non_string(value):
    with pytest.raises(TypeError):
        parse_junit_cases(value)


# --- classify_runs: transitions -------------------------------------------


def test_classification_across_ordered_runs():
    runs = [
        _run(_case("steady"), _case("broken", "fail"), _case("wobbly"), _case("regress"), _case("fixed", "fail")),
        _run(_case("steady"), _case("broken", "fail"), _case("wobbly", "fail"), _case("regress"), _case("fixed")),
        _run(_case("steady"), _case("broken", "fail"), _case("wobbly"), _case("regress", "fail"), _case("fixed")),
        _run(_case("steady"), _case("broken", "fail"), _case("wobbly", "fail"), _case("regress", "fail"), _case("fixed")),
    ]
    report = classify_runs(runs)
    tests = _by_id(report)
    assert report.run_count == 4
    assert tests["suite.steady"].classification == STABLE_PASS
    assert tests["suite.broken"].classification == STABLE_FAIL
    assert tests["suite.wobbly"].classification == FLAKY
    assert tests["suite.regress"].classification == NEWLY_REGRESSED
    assert tests["suite.fixed"].classification == FLAKY


def test_pass_then_fail_is_newly_regressed_but_pass_fail_pass_is_flaky():
    assert classify_runs([_run(_case("t")), _run(_case("t", "fail"))]).tests[0].classification == NEWLY_REGRESSED
    flaky = classify_runs([_run(_case("t")), _run(_case("t", "fail")), _run(_case("t"))]).tests[0]
    assert flaky.classification == FLAKY


def test_single_run_has_no_flips_and_exact_rates():
    report = classify_runs([_run(_case("only", "fail"))])
    (test,) = report.tests
    assert test.classification == STABLE_FAIL
    assert test.flakiness == 0.0
    assert test.pass_rate == 0.0
    assert (test.executed, test.passed, test.failed) == (1, 0, 1)


def test_pass_rate_and_flakiness_are_exact_fractions():
    runs = [_run(_case("t")), _run(_case("t", "fail")), _run(_case("t")), _run(_case("t"))]
    (test,) = classify_runs(runs).tests
    assert test.pass_rate == 3 / 4
    assert test.flakiness == 2 / 3
    assert test.failed == 1


def test_missing_from_some_runs_uses_only_runs_where_present():
    runs = [_run(_case("late")), _run(), _run(_case("late", "fail"))]
    (test,) = classify_runs(runs).tests
    assert test.executed == 2
    assert test.classification == NEWLY_REGRESSED


def test_duplicate_identifier_in_one_run_fails_if_any_instance_fails():
    runs = [_run(_case("d"), _case("d", "fail"))]
    (test,) = classify_runs(runs).tests
    assert test.classification == STABLE_FAIL
    assert test.failed == 1


def test_duplicate_identifier_passed_and_skipped_counts_as_passed():
    (test,) = classify_runs([_run(_case("d"), _case("d", "skip"))]).tests
    assert test.passed == 1 and test.skipped == 0


# --- classify_runs: skipped tests -----------------------------------------


def test_skipped_runs_are_excluded_from_pass_rate_and_classification():
    runs = [_run(_case("s", "skip")), _run(_case("s")), _run(_case("s", "skip")), _run(_case("s"))]
    (test,) = classify_runs(runs).tests
    assert test.classification == STABLE_PASS
    assert test.executed == 2
    assert test.skipped == 2
    assert test.pass_rate == 1.0
    assert test.flakiness == 0.0


def test_tests_skipped_in_every_run_are_listed_separately():
    runs = [_run(_case("zeta", "skip"), _case("alpha", "skip")), _run(_case("zeta", "skip"), _case("alpha", "skip"))]
    report = classify_runs(runs)
    assert report.tests == ()
    assert report.skipped_only == ("suite.alpha", "suite.zeta")


# --- classify_runs: empty input and durations ------------------------------


def test_no_runs_gives_empty_report():
    report = classify_runs([])
    assert report.run_count == 0
    assert report.tests == ()
    assert report.skipped_only == ()


def test_empty_suites_give_empty_report():
    report = classify_runs(["<testsuites/>", "", _run()])
    assert report.run_count == 3
    assert report.tests == ()


def test_duration_p95_uses_nearest_rank():
    runs = [_run(_case("t", time=str(i))) for i in range(1, 21)]
    (test,) = classify_runs(runs).tests
    assert test.duration_p95 == 19.0


def test_duration_p95_single_value_and_sum_of_duplicates():
    (test,) = classify_runs([_run(_case("t", time="0.25"))]).tests
    assert test.duration_p95 == 0.25
    dup = classify_runs([_run(_case("d", time="1"), _case("d", time="2"))]).tests[0]
    assert dup.duration_p95 == 3.0


def test_rejects_non_sequence_and_bad_run_items():
    with pytest.raises(TypeError):
        classify_runs("<testsuites/>")
    with pytest.raises(TypeError):
        classify_runs(None)
    with pytest.raises(TypeError):
        classify_runs([None])
    with pytest.raises(ValueError):
        classify_runs([_run(), "<!DOCTYPE testsuites><testsuites/>"])


# --- ranking and rendering -------------------------------------------------


def test_ranking_by_flakiness_then_failures_then_identifier():
    runs = [
        _run(_case("b_flaky"), _case("a_flaky"), _case("c_bad", "fail"), _case("d_ok")),
        _run(_case("b_flaky", "fail"), _case("a_flaky"), _case("c_bad", "fail"), _case("d_ok")),
    ]
    order = [t.identifier for t in classify_runs(runs).tests]
    # flakiness: b_flaky 1.0, a_flaky 0.0 ; c_bad 0.0 and d_ok 0.0 with failures ranking first
    assert order == ["suite.b_flaky", "suite.c_bad", "suite.a_flaky", "suite.d_ok"]


def test_json_is_sorted_and_deterministic():
    runs = [_run(_case("x", "fail"), _case("y", "skip")), _run(_case("x"), _case("z"))]
    first = report_to_json(classify_runs(runs))
    assert first == report_to_json(classify_runs(runs))
    payload = json.loads(first)
    assert list(payload) == ["run_count", "skipped_only", "tests"]
    assert payload["skipped_only"] == ["suite.y"]
    assert list(payload["tests"][0]) == sorted(payload["tests"][0])


def test_markdown_table_ranked_and_escaped():
    runs = [_run(_case("p|q")), _run(_case("p|q", "fail")), _run(_case("skipme", "skip"))]
    text = report_to_markdown(classify_runs(runs))
    assert "| 1 | suite.p\\|q | newly_regressed | 2 | 1 | 1 | 0 | 0.5000 | 1.0000 | 0.000 |" in text
    assert "## Skipped in every run" in text
    assert "- suite.skipme" in text


def test_markdown_empty_report():
    text = report_to_markdown(classify_runs([]))
    assert "Runs analysed: 0" in text
    assert "_no executed tests_" in text
    assert "## Skipped" not in text
