from __future__ import annotations

import json

import pytest

from repo_ready.junit_flakiness_d27o10c_220 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    TestCase,
    UnsafeXMLError,
    analyze_junit_documents,
    classify_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)

DOCTYPE_DOC = (
    '<?xml version="1.0"?>\n'
    '<!DOCTYPE r [<!ENTITY e "EXPANDED">]>\n'
    "<testsuites><testsuite><testcase classname=\"a\" name=\"t\">"
    "<system-out>&e;</system-out></testcase></testsuite></testsuites>"
)


def _suite(*cases: str) -> str:
    return "<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>"


def _case(name: str, status: str = "passed", time: str | None = None) -> str:
    attr = f' time="{time}"' if time is not None else ""
    body = {
        "passed": "",
        "failed": "<failure message=\"boom\">trace</failure>",
        "error": "<error message=\"x\"/>",
        "skipped": "<skipped/>",
    }[status]
    return f'<testcase classname="suite" name="{name}"{attr}>{body}</testcase>'


def _run(*pairs: tuple[str, str], time: float | None = None) -> list[TestCase]:
    """Build one run's cases from (name, status) pairs."""
    cases = []
    for name, status in pairs:
        cases.append(
            TestCase(
                identifier=f"suite.{name}",
                status=status,
                duration=time,
            )
        )
    return cases


def _by_id(report):
    return {t.identifier: t for t in report.tests}


# ---------------------------------------------------------------- C1: parsing


def test_parse_collects_cases_in_document_order_with_namespaces():
    xml = (
        '<ns:testsuites xmlns:ns="urn:x"><ns:testsuite>'
        '<ns:testcase classname="a.B" name="ok" time="0.5"/>'
        '<ns:testcase classname="a.B" name="bad"><ns:failure/></ns:testcase>'
        '<ns:testcase name="sk"><ns:skipped/></ns:testcase>'
        "</ns:testsuite></ns:testsuites>"
    )
    cases = parse_junit_xml(xml)
    assert [(c.identifier, c.status, c.duration) for c in cases] == [
        ("a.B.ok", "passed", 0.5),
        ("a.B.bad", "failed", None),
        ("sk", "skipped", None),
    ]


def test_parse_error_element_counts_as_failed():
    cases = parse_junit_xml(_suite('<testcase name="e"><error/></testcase>'))
    assert cases[0].status == "failed"


def test_parse_rejects_doctype_in_utf8_bytes():
    with pytest.raises(UnsafeXMLError):
        parse_junit_xml(DOCTYPE_DOC.encode("utf-8"))


def test_parse_rejects_doctype_in_text():
    with pytest.raises(UnsafeXMLError):
        parse_junit_xml(DOCTYPE_DOC)


def test_parse_rejects_doctype_utf16_with_bom_bytes():
    with pytest.raises(UnsafeXMLError):
        parse_junit_xml(DOCTYPE_DOC.encode("utf-16"))


def test_parse_rejects_doctype_utf16_without_bom_bytes():
    # Without a BOM the parser detects UTF-16 by itself; a search of the bytes
    # for "<!DOCTYPE" would miss this, the parser's doctype hook does not.
    data = DOCTYPE_DOC.encode("utf-16-le")
    assert b"<!DOCTYPE" not in data
    with pytest.raises(UnsafeXMLError):
        parse_junit_xml(data)


def test_parse_rejects_doctype_utf16_without_bom_big_endian_bytes():
    with pytest.raises(UnsafeXMLError):
        parse_junit_xml(DOCTYPE_DOC.encode("utf-16-be"))


def test_parse_rejects_doctype_text_declaring_utf16():
    text = DOCTYPE_DOC.replace('"1.0"?>', '"1.0" encoding="UTF-16"?>')
    with pytest.raises(UnsafeXMLError):
        parse_junit_xml(text)


def test_parse_rejects_doctype_without_entities():
    # Any DOCTYPE is refused, not only ones that define entities.
    xml = '<!DOCTYPE testsuites><testsuites><testsuite/></testsuites>'
    with pytest.raises(UnsafeXMLError):
        parse_junit_xml(xml)


def test_parse_rejects_external_entity_doctype():
    xml = (
        '<!DOCTYPE r SYSTEM "file:///etc/passwd">'
        "<testsuites><testsuite><testcase name=\"t\">&x;</testcase>"
        "</testsuite></testsuites>"
    )
    with pytest.raises(UnsafeXMLError):
        parse_junit_xml(xml.encode())


def test_doctype_error_does_not_leak_document_content():
    with pytest.raises(UnsafeXMLError) as info:
        parse_junit_xml(DOCTYPE_DOC)
    assert "EXPANDED" not in str(info.value)
    assert "ENTITY" not in str(info.value)


def test_parse_malformed_xml_raises_value_error_without_content():
    with pytest.raises(ValueError, match="malformed JUnit XML") as info:
        parse_junit_xml("<testsuites><testcase name='SECRET-TOKEN'></testsuites>")
    assert "SECRET-TOKEN" not in str(info.value)


def test_parse_rejects_non_string_non_bytes():
    with pytest.raises(TypeError):
        parse_junit_xml(None)  # type: ignore[arg-type]


def test_parse_empty_and_whitespace_documents():
    assert parse_junit_xml("") == []
    assert parse_junit_xml(b"  \n\t ") == []
    assert parse_junit_xml("<testsuites/>") == []


def test_parse_invalid_time_is_ignored():
    cases = parse_junit_xml(_suite(_case("a", time="nan"), _case("b", time="-1")))
    assert [c.duration for c in cases] == [None, None]


# ------------------------------------------------ C2: cross-run classification


def test_stable_pass_and_stable_fail():
    report = classify_runs(
        [
            _run(("p", "passed"), ("f", "failed")),
            _run(("p", "passed"), ("f", "failed")),
        ]
    )
    tests = _by_id(report)
    assert tests["suite.p"].classification == STABLE_PASS
    assert tests["suite.p"].pass_rate == 1.0
    assert tests["suite.f"].classification == STABLE_FAIL
    assert tests["suite.f"].pass_rate == 0.0


def test_alternating_runs_are_flaky():
    report = classify_runs(
        [_run(("t", "passed")), _run(("t", "failed")), _run(("t", "passed"))]
    )
    t = _by_id(report)["suite.t"]
    assert t.classification == FLAKY
    assert t.transitions == 2
    assert t.flakiness == 1.0


def test_pass_then_fail_is_newly_regressed():
    report = classify_runs(
        [_run(("t", "passed")), _run(("t", "passed")), _run(("t", "failed"))]
    )
    assert _by_id(report)["suite.t"].classification == NEWLY_REGRESSED


def test_pass_then_persistent_failure_is_newly_regressed():
    report = classify_runs(
        [_run(("t", "passed")), _run(("t", "failed")), _run(("t", "failed"))]
    )
    t = _by_id(report)["suite.t"]
    assert t.classification == NEWLY_REGRESSED
    assert t.transitions == 1


def test_fail_then_recovery_is_flaky_not_regressed():
    report = classify_runs([_run(("t", "failed")), _run(("t", "passed"))])
    assert _by_id(report)["suite.t"].classification == FLAKY


def test_regression_then_recovery_then_failure_is_flaky():
    report = classify_runs(
        [
            _run(("t", "passed")),
            _run(("t", "failed")),
            _run(("t", "passed")),
            _run(("t", "failed")),
        ]
    )
    assert _by_id(report)["suite.t"].classification == FLAKY


def test_pass_rate_is_exact_ratio_of_executed_runs():
    report = classify_runs(
        [_run(("t", "passed")), _run(("t", "failed")), _run(("t", "passed"))]
    )
    t = _by_id(report)["suite.t"]
    assert (t.passed_runs, t.failed_runs, t.executed_runs) == (2, 1, 3)
    assert t.pass_rate == 2 / 3


def test_duration_p95_nearest_rank():
    durations = [float(i) for i in range(1, 21)]  # 1..20
    runs = [
        [TestCase("suite.t", "passed", d)] for d in durations
    ]
    t = _by_id(classify_runs(runs))["suite.t"]
    # ceil(0.95 * 20) = 19th smallest value
    assert t.duration_p95 == 19.0


def test_duration_p95_single_value_and_missing_durations():
    t = _by_id(classify_runs([[TestCase("suite.t", "passed", 2.5)]]))["suite.t"]
    assert t.duration_p95 == 2.5
    t = _by_id(classify_runs([[TestCase("suite.t", "passed")]]))["suite.t"]
    assert t.duration_p95 is None


def test_duration_p95_ignores_skipped_runs():
    runs = [
        [TestCase("suite.t", "passed", 1.0)],
        [TestCase("suite.t", "skipped", 99.0)],
    ]
    assert _by_id(classify_runs(runs))["suite.t"].duration_p95 == 1.0


def test_skipped_run_is_ignored_for_classification_and_rate():
    report = classify_runs(
        [_run(("t", "passed")), _run(("t", "skipped")), _run(("t", "passed"))]
    )
    t = _by_id(report)["suite.t"]
    assert t.classification == STABLE_PASS
    assert t.pass_rate == 1.0
    assert t.executed_runs == 2
    assert t.skipped_runs == 1
    assert t.history == ("passed", "skipped", "passed")


def test_skipped_between_failures_does_not_create_flake():
    report = classify_runs(
        [_run(("t", "failed")), _run(("t", "skipped")), _run(("t", "failed"))]
    )
    assert _by_id(report)["suite.t"].classification == STABLE_FAIL


def test_test_skipped_in_every_run_is_not_executed():
    report = classify_runs([_run(("t", "skipped")), _run(("t", "skipped"))])
    assert report.tests == ()
    assert report.not_executed == ("suite.t",)


def test_absent_runs_are_ignored():
    report = classify_runs(
        [_run(("t", "passed")), _run(("other", "passed")), _run(("t", "failed"))]
    )
    t = _by_id(report)["suite.t"]
    assert t.history == ("passed", "absent", "failed")
    assert t.classification == NEWLY_REGRESSED
    assert t.runs == 3


def test_duplicate_identifier_in_one_run_fails_if_any_instance_fails():
    run = [TestCase("suite.t", "passed"), TestCase("suite.t", "failed")]
    t = _by_id(classify_runs([run]))["suite.t"]
    assert t.history == ("failed",)
    assert t.classification == STABLE_FAIL


def test_empty_suites_and_empty_runs_produce_empty_report():
    report = classify_runs([])
    assert report.run_count == 0
    assert report.tests == ()
    assert report.not_executed == ()

    report = classify_runs([[], []])
    assert report.run_count == 2
    assert report.tests == ()
    assert analyze_junit_documents(["<testsuites/>", ""]).tests == ()


def test_analyze_documents_end_to_end_with_skips_and_entities_rejected():
    docs = [
        _suite(_case("a", "passed", "0.1"), _case("b", "skipped")),
        _suite(_case("a", "failed", "0.3"), _case("b", "failed", "0.2")),
    ]
    report = analyze_junit_documents(docs)
    tests = _by_id(report)
    assert tests["suite.a"].classification == NEWLY_REGRESSED
    assert tests["suite.b"].classification == STABLE_FAIL
    assert tests["suite.b"].skipped_runs == 1
    assert tests["suite.a"].duration_p95 == 0.3
    with pytest.raises(UnsafeXMLError):
        analyze_junit_documents([docs[0], DOCTYPE_DOC])


# ------------------------------------------------ C3: deterministic output


def _sample_report():
    runs = [
        _run(("steady", "passed"), ("flip", "passed"), ("broken", "failed"),
             ("zz", "passed"), ("aa", "passed")),
        _run(("steady", "passed"), ("flip", "failed"), ("broken", "failed"),
             ("zz", "failed"), ("aa", "passed")),
        _run(("steady", "passed"), ("flip", "passed"), ("broken", "failed"),
             ("zz", "failed"), ("aa", "passed")),
    ]
    return classify_runs(runs)


def test_json_is_deterministic_sorted_and_stable_across_calls():
    first = to_json(_sample_report())
    second = to_json(_sample_report())
    assert first == second
    data = json.loads(first)
    assert list(data) == sorted(data)
    identifiers = [t["identifier"] for t in data["tests"]]
    assert identifiers == sorted(identifiers)
    assert data["run_count"] == 3
    flip = next(t for t in data["tests"] if t["identifier"] == "suite.flip")
    assert flip["classification"] == FLAKY
    assert flip["pass_rate"] == 2 / 3
    assert json.loads(to_json(classify_runs([])))["tests"] == []


def test_json_key_order_is_independent_of_input_order():
    runs = [
        _run(("b", "passed"), ("a", "failed")),
        _run(("a", "passed"), ("b", "failed")),
    ]
    reversed_cases = [list(reversed(run)) for run in runs]
    assert to_json(classify_runs(runs)) == to_json(classify_runs(reversed_cases))


def test_markdown_ranks_flaky_first_then_failures():
    md = to_markdown(_sample_report())
    rows = [line for line in md.splitlines() if line.startswith("| ") and line[2:3].isdigit()]
    names = [row.split("|")[2].strip() for row in rows]
    # flip: flakiness 1.0; zz: 0.5 (P F F); broken: 0.0 with 3 failures;
    # aa and steady: 0.0 with no failures, ordered by identifier.
    assert names == [
        "suite.flip",
        "suite.zz",
        "suite.broken",
        "suite.aa",
        "suite.steady",
    ]
    assert "| 1 | suite.flip | flaky |" in md


def test_markdown_escapes_pipes_and_empty_report_message():
    report = classify_runs([[TestCase("a|b", "failed")], [TestCase("a|b", "failed")]])
    md = to_markdown(report)
    assert "a\\|b" in md
    assert "No executed tests" in to_markdown(classify_runs([]))


def test_markdown_lists_not_executed_tests():
    report = classify_runs([[TestCase("suite.s", "skipped")]])
    assert "Not executed in any run: suite.s" in to_markdown(report)
