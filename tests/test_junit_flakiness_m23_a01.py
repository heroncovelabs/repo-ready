"""Tests for the multi-run JUnit flakiness classifier."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_m23_a01 as jf

CHILD = {
    "P": "",
    "F": "<failure/>",
    "E": "<error/>",
    "S": "<skipped/>",
    "R": "<flakyFailure/>",
}


def suite(body: str) -> str:
    return f"<testsuite>{body}</testsuite>"


def case(code: str = "P", name: str = "t", time: str | None = None) -> str:
    attr = "" if time is None else f' time="{time}"'
    return f'<testcase classname="c" name="{name}"{attr}>{CHILD[code]}</testcase>'


def runs(codes: str) -> list[jf.RunResult]:
    """One run per code; ``-`` means the test is absent."""
    return [
        jf.parse_junit_run(f"r{i}", suite("" if code == "-" else case(code)))
        for i, code in enumerate(codes)
    ]


def only(codes: str) -> jf.TestRecord:
    (record,) = jf.classify_runs(runs(codes)).tests
    return record


@pytest.mark.parametrize(
    ("codes", "expected", "rate", "flakiness"),
    [
        ("PPP", "stable_pass", Fraction(1), Fraction(0)),
        ("FE", "stable_fail", Fraction(0), Fraction(0)),
        ("PPF", "newly_regressed", Fraction(2, 3), Fraction(0)),
        ("PFF", "newly_regressed", Fraction(1, 3), Fraction(0)),
        ("PSF-", "newly_regressed", Fraction(1, 2), Fraction(0)),
        ("FP", "flaky", Fraction(1, 2), Fraction(1)),
        ("PFP", "flaky", Fraction(2, 3), Fraction(1)),
        ("FFP", "flaky", Fraction(1, 3), Fraction(1, 2)),
        ("R", "flaky", Fraction(1), Fraction(1)),
        ("PR", "flaky", Fraction(1), Fraction(1)),
        ("SPS", "stable_pass", Fraction(1), Fraction(0)),
    ],
)
def test_transitions(
    codes: str, expected: str, rate: Fraction, flakiness: Fraction
) -> None:
    record = only(codes)
    assert record.classification == expected
    assert record.pass_rate == rate
    assert record.flakiness == flakiness


def test_skipped_only_is_listed_separately() -> None:
    report = jf.classify_runs(runs("SS"))
    assert report.ranked == ()
    (record,) = report.never_executed
    assert record.classification is None
    assert record.pass_rate is None
    assert record.duration_p95 is None
    data = json.loads(jf.render_json(report))
    assert data["tests"] == []
    assert data["never_executed"][0]["pass_rate"] is None
    assert "## Never executed\n\n- c::t\n" in jf.render_markdown(report)


@pytest.mark.parametrize("status", ["notrun", "disabled"])
def test_not_run_status_is_skipped(status: str) -> None:
    xml = suite(f'<testcase name="t" status="{status}"/>')
    assert jf.parse_junit_run("r", xml).attempts[0].status == jf.SKIPPED


@pytest.mark.parametrize(
    "xml",
    ["<testsuite/>", "<testsuites/>", "<testsuites><testsuite/></testsuites>"],
)
def test_empty_suites(xml: str) -> None:
    report = jf.classify_runs([jf.parse_junit_run("r", xml)])
    assert report.tests == ()
    assert "No executed tests." in jf.render_markdown(report)


def test_namespaces_nesting_bom_and_declaration() -> None:
    xml = (
        '\ufeff<?xml version="1.0" encoding="UTF-8"?><!-- <!DOCTYPE x> -->'
        '<testsuites xmlns="urn:x"><testsuite><testsuite>'
        '<testcase name="t"><system-out><![CDATA[<!DOCTYPE html>]]></system-out>'
        "<rerunError/></testcase></testsuite></testsuite></testsuites>"
    )
    (attempt,) = jf.parse_junit_run("r", xml).attempts
    assert (attempt.classname, attempt.status) == ("", jf.FLAKY_RUN)


@pytest.mark.parametrize(
    "prolog",
    [
        "<!DOCTYPE testsuite>",
        '<!DOCTYPE testsuite [<!ENTITY a "aaaa">]>',
        '<!DOCTYPE testsuite SYSTEM "file:///etc/passwd">',
        '<?xml version="1.0"?>\n<!-- c -->\n<!DOCTYPE testsuite>',
        '<!ENTITY a "b">',
    ],
)
def test_entity_rejection(prolog: str) -> None:
    with pytest.raises(jf.UnsafeXMLError):
        jf.parse_junit_run("r", prolog + "<testsuite/>")


@pytest.mark.parametrize(
    "xml",
    [
        "",
        "  \n",
        "<testsuite>",
        "<!-- open",
        "<?open",
        "<html/>",
        "<testcase name='t'/>",
        "<testsuite>&a;</testsuite>",
        "<testsuite>\ud800</testsuite>",
        suite("<testcase/>"),
        suite('<testcase name="  "/>'),
    ],
)
def test_bad_xml(xml: str) -> None:
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_run("r", xml)


@pytest.mark.parametrize("bad", [None, 1, b"<testsuite/>"])
def test_parse_types(bad: object) -> None:
    with pytest.raises(TypeError):
        jf.parse_junit_run("r", bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        jf.parse_junit_run(bad, "<testsuite/>")  # type: ignore[arg-type]


@pytest.mark.parametrize("run_id", ["", " r", "r ", "a\nb", "x" * 201])
def test_bad_run_id(run_id: str) -> None:
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_run(run_id, "<testsuite/>")


def test_length_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    jf.parse_junit_run("x" * 200, "<testsuite/>")
    jf.parse_junit_run("r", suite(case(name="n" * 4096)))
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_run("r", suite(case(name="n" * 4097)))
    monkeypatch.setattr(jf, "MAX_XML_CHARS", len("<testsuite/>"))
    jf.parse_junit_run("r", "<testsuite/>")
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_run("r", "<testsuite/> ")


def test_case_and_run_count_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jf, "MAX_TEST_CASES", 2)
    jf.parse_junit_run("r", suite(case() * 2))
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_run("r", suite(case() * 3))
    monkeypatch.setattr(jf, "MAX_RUNS", 2)
    jf.classify_runs(runs("PP"))
    with pytest.raises(jf.JUnitError):
        jf.classify_runs(runs("PPP"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0", "0"),
        ("1.500", "1.5"),
        (".25", "0.25"),
        ("2.", "2"),
        ("1,234.5", "1234.5"),
        ("1.5E-3", "0.0015"),
        ("1000000000", "1000000000"),
        ("1" + " " * 70, "1"),
        ("0." + "0" * 61 + "1", "0." + "0" * 61 + "1"),
    ],
)
def test_valid_times(raw: str, expected: str) -> None:
    run = jf.parse_junit_run("r", suite(case(time=raw)))
    data = json.loads(jf.render_json(jf.classify_runs([run])))
    assert data["tests"][0]["duration_p95_seconds"] == expected


@pytest.mark.parametrize(
    "raw",
    ["", "-1", "nan", "inf", "1,23", "abc", "1000000000.1", "0." + "0" * 62 + "1"],
)
def test_invalid_times(raw: str) -> None:
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_run("r", suite(case(time=raw)))


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count: int, expected: int) -> None:
    samples = tuple(Decimal(i) for i in range(count, 0, -1))
    record = jf.TestRecord("c", "t", ("passed",), samples)
    assert record.duration_p95 == expected


def test_skipped_duration_ignored() -> None:
    run = jf.parse_junit_run("r", suite(case("S", time="9") + case(time="1")))
    assert jf.classify_runs([run]).tests[0].durations == (Decimal(1),)


@pytest.mark.parametrize(
    ("codes", "expected"),
    [("FP", "flaky"), ("PF", "failed"), ("PP", "passed"), ("SS", "skipped")],
)
def test_repeated_case_in_one_run(codes: str, expected: str) -> None:
    run = jf.parse_junit_run("r", suite("".join(case(c) for c in codes)))
    assert jf.classify_runs((run,)).tests[0].history == (expected,)


def test_ranking_and_exact_output() -> None:
    codes = {"a": "PPP", "b": "PFF", "c": "FFF", "d": "PFP", "e": "FFP"}
    results = [
        jf.parse_junit_run(
            f"r{i}", suite("".join(case(v[i], name) for name, v in codes.items()))
        )
        for i in range(3)
    ]
    report = jf.classify_runs(results)
    assert [t.name for t in report.ranked] == ["d", "e", "c", "b", "a"]
    output = jf.render_json(report)
    assert output == jf.render_json(jf.classify_runs(results))
    assert output.endswith("}\n")
    first = json.loads(output)["tests"][0]
    assert first == {
        "classification": "flaky",
        "classname": "c",
        "duration_p95_seconds": None,
        "executed_runs": 3,
        "failure_count": 1,
        "flakiness": "1/1",
        "history": ["passed", "failed", "passed"],
        "name": "d",
        "pass_rate": "2/3",
    }
    assert (
        "| 1 | c::d | flaky | 1/1 | 2/3 | 1 | 3 | - | passed, failed, passed |\n"
        in jf.render_markdown(report)
    )


def test_markdown_escaping() -> None:
    run = jf.parse_junit_run("r", suite(case(name="a|b&#10;c")))
    assert "c::a\\|b\\\\nc" in jf.render_markdown(jf.classify_runs([run]))


@pytest.mark.parametrize("bad", [None, "x", [1], iter([])])
def test_classify_types(bad: object) -> None:
    with pytest.raises(TypeError):
        jf.classify_runs(bad)  # type: ignore[arg-type]


def test_classify_empty_and_duplicate_ids() -> None:
    with pytest.raises(jf.JUnitError):
        jf.classify_runs([])
    with pytest.raises(jf.JUnitError):
        jf.classify_runs(runs("P") * 2)


@pytest.mark.parametrize("render", [jf.render_json, jf.render_markdown])
def test_render_types(render) -> None:
    with pytest.raises(TypeError):
        render({})


@pytest.mark.parametrize(
    ("factory", "error"),
    [
        (lambda: jf.CaseAttempt("c", "t", "ok"), jf.JUnitError),
        (lambda: jf.CaseAttempt("c", "t", 1), TypeError),
        (lambda: jf.CaseAttempt(None, "t", "passed"), TypeError),
        (lambda: jf.CaseAttempt("c", "t", "passed", 1.0), TypeError),
        (lambda: jf.CaseAttempt("c", "t", "passed", Decimal("NaN")), jf.JUnitError),
        (lambda: jf.RunResult("r", []), TypeError),
        (lambda: jf.RunResult("r", (1,)), TypeError),
        (lambda: jf.TestRecord("c", "t", ()), jf.JUnitError),
        (lambda: jf.TestRecord("c", "t", ("absent",)), jf.JUnitError),
        (lambda: jf.TestRecord("c", "t", ("ok",)), jf.JUnitError),
        (lambda: jf.TestRecord("c", "t", (1,)), TypeError),
        (lambda: jf.TestRecord("c", "t", ("skipped",), (Decimal(1),)), jf.JUnitError),
        (lambda: jf.FlakinessReport((), ()), jf.JUnitError),
        (lambda: jf.FlakinessReport(("r", "r"), ()), jf.JUnitError),
        (lambda: jf.FlakinessReport(["r"], ()), TypeError),
        (lambda: jf.FlakinessReport(("r",), (1,)), TypeError),
        (
            lambda: jf.FlakinessReport(
                ("r",), (jf.TestRecord("c", "t", ("passed", "passed")),)
            ),
            jf.JUnitError,
        ),
        (
            lambda: jf.FlakinessReport(
                ("r",), (jf.TestRecord("c", "t", ("passed",)),) * 2
            ),
            jf.JUnitError,
        ),
    ],
)
def test_model_validation(factory, error: type[Exception]) -> None:
    with pytest.raises(error):
        factory()
