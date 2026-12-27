import json

import pytest

from repo_ready.junit_flakiness_d27o10c_093 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    MalformedJUnitXMLError,
    UnsafeJUnitXMLError,
    analyze_runs,
    parse_junit_xml,
    ranked_tests,
    to_json,
    to_markdown,
)


def suite(*cases: str) -> str:
    return '<?xml version="1.0"?><testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"/>'


def bad(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"><failure message="m">boom</failure></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="0"><skipped/></testcase>'


def runs_for(name: str, outcomes: str) -> list:
    """outcomes: string of 'P' (pass), 'F' (fail), 'S' (skip), oldest first."""
    result = []
    for i, code in enumerate(outcomes):
        case = {"P": ok(name), "F": bad(name), "S": skip(name)}[code]
        result.append((f"run{i}", suite(case)))
    return result


def classify(outcomes: str):
    report = analyze_runs(runs_for("t", outcomes))
    assert len(report.tests) == 1
    return report.tests[0]


# ---- C1: XML parsing and entity rejection -------------------------------

def test_parse_counts_each_status_with_namespaces():
    xml = (
        '<testsuites xmlns="urn:x"><testsuite>'
        '<testcase classname="a" name="p" time="0.5"/>'
        '<testcase classname="a" name="f" time="1.5"><error/></testcase>'
        '<testcase classname="a" name="s"><skipped/></testcase>'
        "</testsuite></testsuites>"
    )
    cases = parse_junit_xml(xml)
    assert [(c.identifier, c.status, c.duration) for c in cases] == [
        ("a.p", "passed", 0.5),
        ("a.f", "failed", 1.5),
        ("a.s", "skipped", 0.0),
    ]


def test_doctype_in_utf8_str_is_rejected():
    doc = '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY e "x">]><r/>'
    with pytest.raises(UnsafeJUnitXMLError):
        parse_junit_xml(doc)


def test_doctype_in_utf8_bytes_is_rejected():
    doc = '<!DOCTYPE r [<!ENTITY e "x">]><r/>'.encode("utf-8")
    with pytest.raises(UnsafeJUnitXMLError):
        parse_junit_xml(doc)


def test_doctype_utf16_with_bom_is_rejected():
    doc = '<!DOCTYPE r [<!ENTITY e "x">]><r/>'.encode("utf-16")
    with pytest.raises(UnsafeJUnitXMLError):
        parse_junit_xml(doc)


def test_doctype_utf16_without_bom_is_rejected():
    # Expat detects UTF-16 without a BOM by itself; a UTF-8 text search misses it.
    doc = '<!DOCTYPE r [<!ENTITY e "x">]><r/>'.encode("utf-16-le")
    with pytest.raises(UnsafeJUnitXMLError):
        parse_junit_xml(doc)


def test_doctype_utf16_big_endian_without_bom_is_rejected():
    doc = '<!DOCTYPE r [<!ENTITY e "x">]><r/>'.encode("utf-16-be")
    with pytest.raises(UnsafeJUnitXMLError):
        parse_junit_xml(doc)


def test_doctype_utf16_without_bom_as_text_is_rejected():
    # Text whose encoding declaration says UTF-16 but which contains a DOCTYPE.
    doc = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE r [<!ENTITY e "x">]><r/>'
    with pytest.raises(UnsafeJUnitXMLError):
        parse_junit_xml(doc)


def test_entity_declaration_without_doctype_is_not_accepted():
    # An entity reference that was never declared must fail, not expand.
    with pytest.raises(MalformedJUnitXMLError):
        parse_junit_xml('<testsuite><testcase name="a">&e;</testcase></testsuite>')


def test_malformed_xml_is_rejected():
    with pytest.raises(MalformedJUnitXMLError):
        parse_junit_xml("<testsuite><testcase>")


def test_invalid_time_attribute_is_rejected():
    with pytest.raises(MalformedJUnitXMLError):
        parse_junit_xml('<testsuite><testcase name="a" time="nan"/></testsuite>')


def test_non_text_input_is_rejected():
    with pytest.raises(TypeError):
        parse_junit_xml(123)  # type: ignore[arg-type]


# ---- C2: multi-run transitions, rates, p95 -----------------------------

def test_stable_pass():
    t = classify("PPPP")
    assert t.classification == STABLE_PASS
    assert t.pass_rate == 1.0
    assert t.flip_count == 0


def test_stable_fail():
    t = classify("FFF")
    assert t.classification == STABLE_FAIL
    assert t.pass_rate == 0.0


def test_pass_then_fail_is_newly_regressed():
    t = classify("PPFF")
    assert t.classification == NEWLY_REGRESSED
    assert t.pass_rate == 0.5
    assert t.flip_count == 1


def test_single_failing_latest_run_after_passes_is_newly_regressed():
    assert classify("PPPF").classification == NEWLY_REGRESSED


def test_fail_then_pass_recovery_is_flaky_not_regressed():
    assert classify("FFP").classification == FLAKY


def test_alternating_is_flaky_with_exact_rate_and_score():
    t = classify("PFPPF")
    assert t.classification == FLAKY
    assert t.pass_rate == 3 / 5
    assert t.flip_count == 3
    assert t.flakiness_score == 3 / 4


def test_single_run_is_stable_not_flaky():
    t = classify("F")
    assert t.classification == STABLE_FAIL
    assert t.flakiness_score == 0.0


def test_skipped_runs_are_excluded_from_rate_and_classification():
    t = classify("PSFS")
    assert t.classification == NEWLY_REGRESSED
    assert t.executed_runs == 2
    assert t.skipped_runs == 2
    assert t.pass_rate == 0.5


def test_run_order_is_respected_not_sorted():
    # Same outcomes reversed are a recovery, not a regression.
    assert classify("FFPP").classification == FLAKY
    assert classify("PPFF").classification == NEWLY_REGRESSED


def test_missing_from_some_runs_counts_only_seen_runs():
    runs = [
        ("r0", suite(ok("a"))),
        ("r1", suite(ok("b"))),
        ("r2", suite(bad("a"))),
    ]
    report = analyze_runs(runs)
    a = next(t for t in report.tests if t.identifier == "pkg.mod.a")
    assert a.runs_seen == 2
    assert a.classification == NEWLY_REGRESSED


def test_duration_p95_nearest_rank():
    durations = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
                 "11", "12", "13", "14", "15", "16", "17", "18", "19", "100"]
    runs = [(f"r{i}", suite(ok("t", d))) for i, d in enumerate(durations)]
    t = analyze_runs(runs).tests[0]
    assert t.duration_p95 == 19.0  # ceil(0.95 * 20) = 19th smallest value


def test_duration_p95_single_sample():
    t = analyze_runs([("r0", suite(ok("t", "2.5")))]).tests[0]
    assert t.duration_p95 == 2.5


def test_duplicate_identifier_in_one_run_fails_if_any_copy_fails():
    run = suite(ok("t"), bad("t"))
    t = analyze_runs([("r0", run)]).tests[0]
    assert t.classification == STABLE_FAIL
    assert t.executed_runs == 1


# ---- C4: skipped tests, empty suites ------------------------------------

def test_skipped_only_test_is_unclassified():
    report = analyze_runs([("r0", suite(skip("s"))), ("r1", suite(skip("s")))])
    assert report.tests == ()
    assert report.unclassified == ("pkg.mod.s",)


def test_skipped_only_test_has_no_pass_rate_and_is_in_markdown_footer():
    report = analyze_runs([("r0", suite(skip("s")))])
    assert "Unclassified" in to_markdown(report)
    assert "pkg.mod.s" in to_markdown(report)


def test_empty_suite_yields_no_tests():
    report = analyze_runs([("r0", "<testsuites/>"), ("r1", "<testsuite></testsuite>")])
    assert report.tests == ()
    assert report.unclassified == ()
    assert report.run_ids == ("r0", "r1")


def test_empty_text_yields_no_cases():
    assert parse_junit_xml("   \n") == ()
    assert parse_junit_xml(b"") == ()


def test_no_runs_yields_empty_report():
    report = analyze_runs([])
    assert report.tests == () and report.run_ids == ()
    assert json.loads(to_json(report))["tests"] == []


# ---- C3: deterministic JSON and Markdown --------------------------------

def _sample_runs():
    return [
        ("r0", suite(ok("a"), bad("b"), ok("c"), ok("d"))),
        ("r1", suite(bad("a"), bad("b"), ok("c"), skip("d"))),
        ("r2", suite(ok("a"), bad("b"), bad("c"), ok("d"))),
        ("r3", suite(bad("a"), bad("b"), ok("c"), ok("d"))),
    ]


def test_json_is_deterministic_and_sorted():
    first = to_json(analyze_runs(_sample_runs()))
    second = to_json(analyze_runs(_sample_runs()))
    assert first == second
    payload = json.loads(first)
    assert list(payload) == sorted(payload)
    assert payload["counts"] == {
        "stable_pass": 1, "stable_fail": 1, "flaky": 2, "newly_regressed": 0,
    }
    assert [t["identifier"] for t in payload["tests"]][0] == "pkg.mod.a"


def test_json_ranks_by_flakiness_then_failures():
    payload = json.loads(to_json(analyze_runs(_sample_runs())))
    order = [t["identifier"] for t in payload["tests"]]
    # a: P F P F -> 3 flips / 3 gaps = 1.0; c: P P F P -> 2/3; b: stable fail
    assert order == ["pkg.mod.a", "pkg.mod.c", "pkg.mod.b", "pkg.mod.d"]
    assert payload["tests"][0]["flakiness_score"] == 1.0


def test_ranking_tie_breaks_by_failure_count_then_name():
    runs = [
        ("r0", suite(bad("x"), ok("y"))),
        ("r1", suite(bad("x"), ok("y"))),
    ]
    order = [t.identifier for t in ranked_tests(analyze_runs(runs))]
    assert order == ["pkg.mod.x", "pkg.mod.y"]


def test_markdown_table_is_ranked_and_deterministic():
    report = analyze_runs(_sample_runs())
    md = to_markdown(report)
    assert md == to_markdown(analyze_runs(_sample_runs()))
    rows = [line for line in md.splitlines() if line.startswith("| ") and line[2].isdigit()]
    assert len(rows) == 4
    assert rows[0].split("|")[2].strip() == "pkg.mod.a"
    assert rows[0].split("|")[3].strip() == FLAKY


def test_markdown_escapes_pipe_in_identifier():
    run = suite('<testcase classname="a|b" name="c" time="1"/>')
    md = to_markdown(analyze_runs([("r0", run)]))
    assert "a\\|b.c" in md
