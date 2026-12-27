"""Tests for the multi-run JUnit parser and flaky-test classifier."""

from __future__ import annotations

import json

import pytest

from repo_ready.junit_flakiness_d27o9b_082 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_junit_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)


def _suite(*cases: str, name: str = "suite") -> str:
    return f'<testsuite name="{name}">{"".join(cases)}</testsuite>'


def _ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"/>'


def _fail(name: str, time: str = "1.0") -> str:
    return (
        f'<testcase classname="pkg.mod" name="{name}" time="{time}">'
        '<failure message="boom">trace</failure></testcase>'
    )


def _skip(name: str) -> str:
    return (
        f'<testcase classname="pkg.mod" name="{name}" time="0">'
        "<skipped/></testcase>"
    )


def _run(*cases: str) -> str:
    return f"<testsuites>{_suite(*cases)}</testsuites>"


def _by_id(report, identifier):
    return next(t for t in report.tests if t.identifier == identifier)


# --- C1: parsing and entity rejection -------------------------------------

DOCTYPE_DOC = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<!DOCTYPE testsuites [<!ENTITY boom "BOOM">]>'
    "<testsuites><testsuite name='s'>"
    '<testcase classname="c" name="t" time="1"><system-out>&boom;</system-out>'
    "</testcase></testsuite></testsuites>"
)


def test_parse_reads_plain_junit_outcomes():
    cases = parse_junit_run(_run(_ok("a"), _fail("b"), _skip("c")))
    assert [(c.identifier, c.status) for c in cases] == [
        ("pkg.mod.a", "passed"),
        ("pkg.mod.b", "failed"),
        ("pkg.mod.c", "skipped"),
    ]
    assert [c.duration_s for c in cases] == [1.0, 1.0, 0.0]


# UTF-16 payloads must not declare a conflicting encoding, so they omit the
# XML declaration; the DOCTYPE alone must be what is refused.
DOCTYPE_BODY = DOCTYPE_DOC.split("?>", 1)[1]


def test_parse_rejects_doctype_utf8_bytes():
    with pytest.raises(ValueError, match="DOCTYPE"):
        parse_junit_run(DOCTYPE_DOC.encode("utf-8"))


def test_parse_rejects_doctype_utf16_with_bom():
    with pytest.raises(ValueError, match="DOCTYPE"):
        parse_junit_run(DOCTYPE_BODY.encode("utf-16"))


def test_parse_rejects_doctype_utf16_without_bom():
    # Expat detects UTF-16 without a BOM by itself; the parser must still see
    # the DOCTYPE through its target, not through a text search.
    raw = DOCTYPE_BODY.encode("utf-16-le")
    assert not raw.startswith(b"\xff\xfe")
    with pytest.raises(ValueError, match="DOCTYPE"):
        parse_junit_run(raw)


def test_parse_rejects_doctype_as_text():
    with pytest.raises(ValueError, match="DOCTYPE"):
        parse_junit_run(DOCTYPE_DOC)


def test_parse_rejects_entity_reference_without_doctype():
    doc = _run(_ok("a")).replace("pkg.mod", "&undefined;")
    with pytest.raises(ValueError):
        parse_junit_run(doc)


def test_parse_rejects_malformed_xml_without_echoing_content():
    with pytest.raises(ValueError, match="malformed") as info:
        parse_junit_run("<testsuites><secret-token-xyz")
    assert "secret-token-xyz" not in str(info.value)


def test_parse_rejects_non_text_input():
    with pytest.raises(TypeError):
        parse_junit_run(123)  # type: ignore[arg-type]


def test_parse_rejects_non_numeric_time():
    with pytest.raises(ValueError, match="time"):
        parse_junit_run(_run('<testcase name="a" time="soon"/>'))


# --- C4: empty suites ------------------------------------------------------

def test_empty_testsuites_document_yields_no_outcomes():
    assert parse_junit_run("<testsuites/>") == ()
    assert parse_junit_run("<testsuites><testsuite name='x'/></testsuites>") == ()


def test_empty_run_list_yields_empty_report():
    report = analyze_junit_runs([])
    assert report.run_count == 0
    assert report.tests == ()
    assert report.skipped_only == ()
    assert report.counts() == {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0}


def test_run_with_empty_suite_counts_as_run_but_not_as_execution():
    report = analyze_junit_runs([_run(_ok("a")), "<testsuites/>", _run(_ok("a"))])
    assert report.run_count == 3
    test = _by_id(report, "pkg.mod.a")
    assert test.executed == 2
    assert test.pass_rate == 1.0


# --- C4: multi-run transitions ---------------------------------------------

def test_stable_pass_across_runs():
    report = analyze_junit_runs([_run(_ok("a")), _run(_ok("a")), _run(_ok("a"))])
    test = _by_id(report, "pkg.mod.a")
    assert test.classification == STABLE_PASS
    assert test.flakiness == 0.0


def test_stable_fail_across_runs():
    report = analyze_junit_runs([_run(_fail("a")), _run(_fail("a"))])
    assert _by_id(report, "pkg.mod.a").classification == STABLE_FAIL


def test_pass_then_fail_is_newly_regressed():
    report = analyze_junit_runs([_run(_ok("a")), _run(_ok("a")), _run(_fail("a"))])
    test = _by_id(report, "pkg.mod.a")
    assert test.classification == NEWLY_REGRESSED
    assert test.pass_rate == round(2 / 3, 6)


def test_pass_then_sustained_fail_is_newly_regressed():
    report = analyze_junit_runs([_run(_ok("a")), _run(_fail("a")), _run(_fail("a"))])
    assert _by_id(report, "pkg.mod.a").classification == NEWLY_REGRESSED


def test_pass_fail_pass_is_flaky():
    report = analyze_junit_runs([_run(_ok("a")), _run(_fail("a")), _run(_ok("a"))])
    test = _by_id(report, "pkg.mod.a")
    assert test.classification == FLAKY
    assert test.flakiness == 1.0
    assert test.pass_rate == round(2 / 3, 6)


def test_fail_then_pass_recovery_is_flaky():
    report = analyze_junit_runs([_run(_fail("a")), _run(_ok("a"))])
    assert _by_id(report, "pkg.mod.a").classification == FLAKY


def test_flip_rate_counts_adjacent_changes():
    # P F F P -> transitions at 1-2 and 3-4 -> 2 flips over 3 gaps.
    report = analyze_junit_runs(
        [_run(_ok("a")), _run(_fail("a")), _run(_fail("a")), _run(_ok("a"))]
    )
    test = _by_id(report, "pkg.mod.a")
    assert test.flakiness == round(2 / 3, 6)
    assert test.classification == FLAKY


def test_exact_pass_rate_and_counts():
    runs = [_run(_ok("a")), _run(_fail("a")), _run(_ok("a")), _run(_ok("a"))]
    test = _by_id(analyze_junit_runs(runs), "pkg.mod.a")
    assert (test.executed, test.passed, test.failed) == (4, 3, 1)
    assert test.pass_rate == 0.75


def test_duration_p95_nearest_rank():
    durations = [str(v) for v in range(1, 21)]  # 1..20 seconds
    runs = [_run(_ok("a", time=d)) for d in durations]
    test = _by_id(analyze_junit_runs(runs), "pkg.mod.a")
    # ceil(0.95 * 20) = 19th smallest value -> 19.0
    assert test.p95_duration_s == 19.0


def test_ranking_orders_by_flakiness_then_failures_then_name():
    runs = [
        _run(_ok("steady"), _fail("broken"), _ok("flip"), _ok("zeta")),
        _run(_ok("steady"), _fail("broken"), _fail("flip"), _fail("zeta")),
        _run(_ok("steady"), _fail("broken"), _ok("flip"), _fail("zeta")),
    ]
    report = analyze_junit_runs(runs)
    order = [t.identifier for t in report.tests]
    # flip: flakiness 1.0; broken: 0.0 but 3 failures; zeta: newly regressed
    # (P P F, flakiness 1/2); steady: 0.0 with 0 failures.
    assert order == [
        "pkg.mod.flip",
        "pkg.mod.zeta",
        "pkg.mod.broken",
        "pkg.mod.steady",
    ]
    assert [t.rank for t in report.tests] == [1, 2, 3, 4]


# --- C4: skipped tests -----------------------------------------------------

def test_skipped_outcomes_do_not_count_toward_pass_rate():
    runs = [_run(_ok("a")), _run(_skip("a")), _run(_ok("a"))]
    test = _by_id(analyze_junit_runs(runs), "pkg.mod.a")
    assert test.executed == 2
    assert test.skipped == 1
    assert test.pass_rate == 1.0
    assert test.classification == STABLE_PASS


def test_skip_between_pass_and_fail_does_not_break_regression():
    runs = [_run(_ok("a")), _run(_skip("a")), _run(_fail("a"))]
    assert _by_id(analyze_junit_runs(runs), "pkg.mod.a").classification == NEWLY_REGRESSED


def test_skipped_only_test_is_listed_and_not_classified():
    runs = [_run(_skip("a"), _ok("b")), _run(_skip("a"), _ok("b"))]
    report = analyze_junit_runs(runs)
    assert report.skipped_only == ("pkg.mod.a",)
    assert [t.identifier for t in report.tests] == ["pkg.mod.b"]
    assert sum(report.counts().values()) == 1


def test_skipped_durations_are_excluded_from_p95():
    runs = [_run(_ok("a", time="2.0")), _run(_skip("a"))]
    assert _by_id(analyze_junit_runs(runs), "pkg.mod.a").p95_duration_s == 2.0


# --- C2/C3: output determinism and formats -------------------------------

def test_json_output_is_sorted_and_deterministic():
    runs = [_run(_ok("b"), _fail("a")), _run(_fail("b"), _ok("a"))]
    first = to_json(analyze_junit_runs(runs))
    second = to_json(analyze_junit_runs(list(runs)))
    assert first == second
    payload = json.loads(first)
    assert payload["run_count"] == 2
    assert first.endswith("\n")
    assert list(payload) == sorted(payload)


def test_markdown_table_is_rank_ordered():
    runs = [_run(_ok("a"), _fail("b")), _run(_fail("a"), _fail("b"))]
    text = to_markdown(analyze_junit_runs(runs))
    rows = [line for line in text.splitlines() if line.startswith("| ") and line[2].isdigit()]
    assert rows[0].split("|")[1].strip() == "1"
    assert "pkg.mod.a" in rows[0]  # P,F is newly regressed with flakiness 1.0
    assert "pkg.mod.b" in rows[1]
    assert len(rows) == 2


def test_markdown_escapes_pipes_in_identifiers():
    runs = [_run('<testcase classname="x|y" name="z" time="1"/>')]
    text = to_markdown(analyze_junit_runs(runs))
    assert "x\\|y.z" in text
