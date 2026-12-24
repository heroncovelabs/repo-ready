"""Tests for repo_ready.junit_flakiness_m23_c01."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_m23_c01 as jf

P, F, S = jf.PASSED, jf.FAILED, jf.SKIPPED
_CHILD = {P: "", F: "<failure/>", S: "<skipped/>"}


def _xml(*cases: tuple[str, str]) -> str:
    body = "".join(
        f'<testcase classname="c" name="{name}" time="1">{_CHILD[s]}</testcase>'
        for name, s in cases
    )
    return f"<testsuite>{body}</testsuite>"


def _report(*statuses: str) -> jf.FlakinessReport:
    return jf.aggregate_runs(
        [jf.parse_run(f"r{i}", [_xml(("t", s))]) for i, s in enumerate(statuses)]
    )


def _timed(time: str) -> str:
    return f'<testsuite><testcase name="t" time="{time}"/></testsuite>'


@pytest.mark.parametrize(
    ("statuses", "expected", "flakiness"),
    [
        ((P,), jf.STABLE_PASS, 0),
        ((P, S, P), jf.STABLE_PASS, 0),
        ((F,), jf.STABLE_FAIL, 0),
        ((F, F), jf.STABLE_FAIL, 0),
        ((P, F), jf.NEWLY_REGRESSED, 0),
        ((P, P, F, S, F), jf.NEWLY_REGRESSED, 0),
        ((F, P), jf.FLAKY, 1),
        ((P, F, P), jf.FLAKY, 1),
        ((P, P, F, P), jf.FLAKY, Fraction(2, 3)),
    ],
)
def test_transitions(statuses, expected, flakiness):
    (test,) = _report(*statuses).ranked
    assert test.classification == expected
    assert test.flakiness == flakiness


def test_retry_within_run_is_flaky_and_documents_are_ordered():
    run = jf.parse_run("r", [_xml(("t", P)), _xml(("t", F))])
    (test,) = jf.aggregate_runs([run]).ranked
    assert test.classification == jf.FLAKY
    assert test.pass_rate == Fraction(1, 2)


def test_skipped_only_tests_are_listed_separately():
    report = _report(S, S)
    assert report.ranked == ()
    (test,) = report.unexecuted
    assert (test.classification, test.pass_rate, test.duration_p95) == (None,) * 3
    assert json.loads(jf.to_json(report))["unexecuted"] == [
        {"classname": "c", "name": "t", "skips": 2}
    ]
    assert "| c | t | 2 |" in jf.to_markdown(report)


@pytest.mark.parametrize(
    "document",
    ["<testsuite/>", "<testsuites/>", "<testsuites><testsuite/></testsuites>"],
)
def test_empty_suites(document):
    report = jf.aggregate_runs([jf.parse_run("r", [document])])
    assert report.tests == ()
    assert json.loads(jf.to_json(report)) == {
        "run_ids": ["r"],
        "tests": [],
        "unexecuted": [],
    }
    assert jf.to_markdown(report).count("\n") == 2


@pytest.mark.parametrize(
    "document",
    [
        "<!DOCTYPE testsuite><testsuite/>",
        '<!DOCTYPE testsuite [<!ENTITY a "aaaa">]><testsuite>&a;</testsuite>',
        '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuite/>',
        '<?xml version="1.0"?><!-- x --><!DOCTYPE testsuite><testsuite/>',
        "<!DOCTYPE testsuite><testsuite/>".encode("utf-16"),
    ],
)
def test_doctype_and_entities_rejected(document):
    with pytest.raises(jf.UnsafeXmlError):
        jf.parse_junit_xml(document)


def test_doctype_text_in_cdata_is_allowed():
    document = (
        '<testsuite><testcase name="t"><system-out><![CDATA[<!DOCTYPE x>]]>'
        "</system-out></testcase></testsuite>"
    )
    assert jf.parse_junit_xml(document)[0].status == P


@pytest.mark.parametrize(
    "document",
    [
        "",
        "  \n",
        b"",
        "<testsuite>",
        "<html/>",
        "<testsuite>&undefined;</testsuite>",
        b'<?xml version="1.0" encoding="no-such"?><testsuite/>',
        "<testsuite><testcase/></testsuite>",
        '<testsuite><testcase name=" "/></testsuite>',
    ],
)
def test_malformed_documents(document):
    with pytest.raises(jf.JunitXmlError):
        jf.parse_junit_xml(document)


def test_format_variants():
    document = (
        '<j:testsuites xmlns:j="urn:x"><j:testsuite><j:testsuite>'
        '<j:testcase name="a"><j:error/><j:skipped/></j:testcase>'
        '</j:testsuite><j:testcase name="b" status="notrun"/>'
        '<j:testcase name="c"/></j:testsuite></j:testsuites>'
    )
    results = jf.parse_junit_xml(document.encode("utf-16"))
    assert [(r.name, r.status, r.duration) for r in results] == [
        ("a", F, None),
        ("b", S, None),
        ("c", P, None),
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0", "0"),
        (" 1.50 ", "1.50"),
        (".5", "0.5"),
        ("1,234.5", "1234.5"),
        ("1.2E-4", "0.00012"),
        ("1e-99", "1e-99"),
        ("1000000000", "1000000000"),
        ("0." + "0" * 30, "0"),
    ],
)
def test_valid_times(text, expected):
    assert jf.parse_junit_xml(_timed(text))[0].duration == Decimal(expected)


@pytest.mark.parametrize(
    "text",
    ["", "-1", "nan", "inf", "abc", "1,23", "1e-100", "1000000000.1", "0." + "0" * 31],
)
def test_invalid_times(text):
    with pytest.raises(jf.JunitXmlError):
        jf.parse_junit_xml(_timed(text))


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    runs = [
        jf.parse_run(f"r{i}", [_timed(str(i))]) for i in range(count, 0, -1)
    ]
    assert jf.aggregate_runs(runs).ranked[0].duration_p95 == expected


def test_ranking_and_exact_output():
    runs = [
        jf.parse_run("1", [_xml(("z", P), ("b", F), ("a", P), ("f", P))]),
        jf.parse_run("2", [_xml(("z", P), ("b", F), ("a", P), ("f", F))]),
        jf.parse_run("3", [_xml(("z", P), ("b", F), ("a", P), ("f", P))]),
    ]
    report = jf.aggregate_runs(runs)
    assert [t.name for t in report.ranked] == ["f", "b", "a", "z"]
    assert jf.to_json(report) == jf.to_json(jf.aggregate_runs(runs))
    first = json.loads(jf.to_json(report))["tests"][0]
    assert first == {
        "classname": "c",
        "name": "f",
        "classification": "flaky",
        "flakiness": "1/1",
        "failures": 1,
        "passes": 2,
        "skips": 0,
        "pass_rate": "2/3",
        "duration_p95_seconds": "1",
    }
    assert jf.to_markdown(report).splitlines()[2] == (
        "| 1 | c | f | flaky | 1/1 | 1 | 2 | 0 | 2/3 | 1 |"
    )


def test_markdown_escapes_names():
    document = '<testsuite><testcase name="a|b_&#10;"/></testsuite>'
    report = jf.aggregate_runs([jf.parse_run("r", [document])])
    assert "a\\|b\\_\\\\u000a" in jf.to_markdown(report)


@pytest.mark.parametrize("value", [None, 1, bytearray(b"<testsuite/>")])
def test_parse_type_errors(value):
    with pytest.raises(TypeError):
        jf.parse_junit_xml(value)


@pytest.mark.parametrize(
    ("run_id", "documents", "error"),
    [
        (1, ["<testsuite/>"], TypeError),
        (" ", ["<testsuite/>"], ValueError),
        ("a\nb", ["<testsuite/>"], ValueError),
        ("r", "<testsuite/>", TypeError),
        ("r", None, TypeError),
        ("r", [1], TypeError),
        ("r", [], ValueError),
    ],
)
def test_parse_run_errors(run_id, documents, error):
    with pytest.raises(error):
        jf.parse_run(run_id, documents)


@pytest.mark.parametrize(
    ("runs", "error"),
    [
        (None, TypeError),
        ("runs", TypeError),
        ([object()], TypeError),
        ([], ValueError),
        ([jf.CiRun("r", ()), jf.CiRun("r", ())], ValueError),
    ],
)
def test_aggregate_errors(runs, error):
    with pytest.raises(error):
        jf.aggregate_runs(runs)


@pytest.mark.parametrize("render", [jf.to_json, jf.to_markdown])
def test_render_type_errors(render):
    with pytest.raises(TypeError):
        render({})


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((1, "t", P), TypeError),
        (("c", 1, P), TypeError),
        (("c", "t", 1), TypeError),
        (("c", "", P), ValueError),
        (("c", "t", "ok"), ValueError),
        (("c", "t", P, 1.0), TypeError),
        (("c", "t", P, Decimal("-0")), ValueError),
        (("c", "t", P, Decimal("NaN")), ValueError),
        (("c", "t", P, Decimal("1000000000.1")), ValueError),
        (("c", "t", P, Decimal("1e-151")), ValueError),
    ],
)
def test_result_validation(args, error):
    with pytest.raises(error):
        jf.TestResult(*args)


def test_result_duration_limits_accepted():
    for value in (Decimal(0), jf.MAX_DURATION_SECONDS, Decimal("1e-150")):
        assert jf.TestResult("", "t", P, value).duration == value


_RESULT = jf.TestResult("c", "t", P)
_TRIAGE = jf.TestTriage("c", "t", ((_RESULT,),))


@pytest.mark.parametrize(
    ("factory", "args", "error"),
    [
        (jf.CiRun, ("r", []), TypeError),
        (jf.CiRun, ("r", (1,)), TypeError),
        (jf.CiRun, ("", ()), ValueError),
        (jf.TestTriage, (1, "t", ((_RESULT,),)), TypeError),
        (jf.TestTriage, ("c", "t", [(_RESULT,)]), TypeError),
        (jf.TestTriage, ("c", "t", ((1,),)), TypeError),
        (jf.TestTriage, ("c", "t", ()), ValueError),
        (jf.TestTriage, ("c", "t", ((),)), ValueError),
        (jf.TestTriage, ("c", "x", ((_RESULT,),)), ValueError),
        (jf.FlakinessReport, (["r"], ()), TypeError),
        (jf.FlakinessReport, (("r",), (1,)), TypeError),
        (jf.FlakinessReport, ((), ()), ValueError),
        (jf.FlakinessReport, (("r", "r"), ()), ValueError),
        (jf.FlakinessReport, (("r",), (_TRIAGE, _TRIAGE)), ValueError),
    ],
)
def test_dataclass_validation(factory, args, error):
    with pytest.raises(error):
        factory(*args)
