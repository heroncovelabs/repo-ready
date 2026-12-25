import json
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_d25o3_031 as jf


def suite(*cases):
    return f"<testsuite>{''.join(cases)}</testsuite>"


def case(name, child="", attrs=""):
    return f'<testcase classname="t" name="{name}" {attrs}>{child}</testcase>'


FAIL = "<failure/>"
SKIP = "<skipped/>"


def only(*documents):
    (test,) = jf.analyze_runs(list(documents)).tests
    return test


def transition_runs():
    patterns = {"a": "PPP", "b": "FFF", "c": "PFP", "d": "PPF", "e": "FPP"}
    return [
        suite(*(case(n, FAIL if p[i] == "F" else "") for n, p in patterns.items()))
        for i in range(3)
    ]


def test_multi_run_transitions_and_ranking():
    report = jf.analyze_runs(transition_runs())
    assert [
        (t.name, t.classification, t.pass_rate, t.flakiness, t.history)
        for t in report.tests
    ] == [
        ("c", jf.FLAKY, Fraction(2, 3), Fraction(1), "PFP"),
        ("e", jf.FLAKY, Fraction(2, 3), Fraction(1, 2), "FPP"),
        ("b", jf.STABLE_FAIL, Fraction(0), Fraction(0), "FFF"),
        ("d", jf.NEWLY_REGRESSED, Fraction(2, 3), Fraction(0), "PPF"),
        ("a", jf.STABLE_PASS, Fraction(1), Fraction(0), "PPP"),
    ]


def test_skipped_and_absent():
    report = jf.analyze_runs(
        [
            suite(case("x"), case("y", SKIP)),
            suite(case("x", SKIP, 'time="9"'), case("y", SKIP)),
            suite(),
            suite(case("x", "<error/>")),
        ]
    )
    (x,) = report.tests
    assert (x.history, x.skipped, x.classification) == (
        "PS-F",
        1,
        jf.NEWLY_REGRESSED,
    )
    assert x.duration_p95 is None
    assert report.skipped_only == (("t", "y"),)


@pytest.mark.parametrize(
    "attrs", ['status="notrun"', 'status="disabled"', 'result="suppressed"']
)
def test_googletest_skips(attrs):
    assert jf.parse_junit_run(suite(case("x", attrs=attrs)))[0].attempts == ()


@pytest.mark.parametrize(
    "document",
    [
        "<testsuites/>",
        "<testsuite/>",
        b"<testsuites><testsuite/></testsuites>",
        '\ufeff<?xml version="1.0"?><testsuite/>',
    ],
)
def test_empty_suites(document):
    assert jf.analyze_runs([document]) == jf.Report(1, (), ())


def test_namespaces_nesting_and_encoding():
    document = (
        '<?xml version="1.0" encoding="UTF-16"?><testsuites xmlns="urn:x">'
        '<testsuite><testsuite><testcase name="é"/></testsuite></testsuite>'
        "</testsuites>"
    ).encode("utf-16")
    assert [c.name for c in jf.parse_junit_run(document)] == ["é"]


@pytest.mark.parametrize(
    "document",
    [
        '<!DOCTYPE testsuite [<!ENTITY a "b">]><testsuite>&a;</testsuite>',
        '<!DOCTYPE testsuite SYSTEM "file:///etc/passwd"><testsuite/>',
        "<!DOCTYPE testsuite><testsuite/>",
        '<!DOCTYPE testsuite [<!ENTITY a "b">]><testsuite/>'.encode("utf-16"),
    ],
)
def test_doctype_and_entities_rejected(document):
    with pytest.raises(ValueError, match="DOCTYPE"):
        jf.parse_junit_run(document)


def test_doctype_text_in_cdata_is_allowed():
    child = "<system-out><![CDATA[<!DOCTYPE html>]]></system-out>"
    assert len(jf.parse_junit_run(suite(case("x", child)))) == 1


@pytest.mark.parametrize(
    "document",
    [
        "",
        "  ",
        b"",
        "<testsuite>",
        "<testsuite>&nope;</testsuite>",
        "<testsuite>\ud800</testsuite>",
        b'<?xml version="1.0" encoding="nope"?><testsuite/>',
        "<html/>",
        "<testsuites><testcase name='x'/></testsuites>",
        "<testsuite><testcase/></testsuite>",
        suite(case(" ")),
        suite(case("x", "<rerunFailure/>")),
        suite(case("x", "<failure/><flakyFailure/>")),
    ],
)
def test_invalid_documents(document):
    with pytest.raises(ValueError):
        jf.parse_junit_run(document)


@pytest.mark.parametrize("document", [None, 1, bytearray(b"<testsuite/>")])
def test_document_type(document):
    with pytest.raises(TypeError):
        jf.parse_junit_run(document)
    with pytest.raises(TypeError):
        jf.analyze_runs([document])


def test_document_length_limit():
    base = "<testsuite/>"
    padded = base + " " * (jf.MAX_DOCUMENT_LENGTH - len(base))
    assert jf.parse_junit_run(padded) == ()
    with pytest.raises(ValueError, match="too large"):
        jf.parse_junit_run(padded + " ")


@pytest.mark.parametrize("runs", ["<testsuite/>", None, iter([])])
def test_runs_type(runs):
    with pytest.raises(TypeError):
        jf.analyze_runs(runs)


def test_run_count_limits():
    assert jf.analyze_runs(("<testsuite/>",) * jf.MAX_RUNS).run_count == jf.MAX_RUNS
    for count in (0, jf.MAX_RUNS + 1):
        with pytest.raises(ValueError):
            jf.analyze_runs(["<testsuite/>"] * count)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("0", "0"),
        (".5", "0.5"),
        ("1.5e1", "15"),
        ("1,234.50", "1234.50"),
        ("1000000000", "1000000000"),
        ("0" * jf.MAX_TIME_CHARS, "0"),
    ],
)
def test_valid_times(text, expected):
    document = suite(case("x", attrs=f'time="{text}"'))
    assert jf.parse_junit_run(document)[0].duration == Decimal(expected)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "-1",
        "NaN",
        "inf",
        "1_0",
        "1,5",
        "1000000000.1",
        "0" * (jf.MAX_TIME_CHARS + 1),
    ],
)
def test_invalid_times(text):
    with pytest.raises(ValueError):
        jf.parse_junit_run(suite(case("x", attrs=f'time="{text}"')))


@pytest.mark.parametrize("count, expected", [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    documents = [
        suite(case("x", attrs=f'time="{i}"')) for i in range(count, 0, -1)
    ]
    assert only(*documents).duration_p95 == expected


@pytest.mark.parametrize(
    "child, passed, failed, classification",
    [
        ("<flakyFailure/><flakyError/>", 1, 2, jf.FLAKY),
        ("<failure/><rerunFailure/>", 0, 2, jf.STABLE_FAIL),
    ],
)
def test_surefire_reruns(child, passed, failed, classification):
    test = only(suite(case("x", child)))
    assert (test.passed, test.failed, test.classification) == (
        passed,
        failed,
        classification,
    )


def test_mixed_duplicates_within_a_run_are_flaky():
    test = only(suite(case("x"), case("x", FAIL)))
    assert (test.history, test.classification, test.flakiness) == ("M", jf.FLAKY, 1)


def test_json_output():
    runs = [
        suite(case("x", attrs='time="0.250"'), case("s", SKIP)),
        suite(case("x", FAIL, 'time="0.100"')),
    ]
    text = jf.render_json(jf.analyze_runs(runs))
    assert text == jf.render_json(jf.analyze_runs(runs))
    data = json.loads(text)
    assert text == json.dumps(data, indent=2, sort_keys=True) + "\n"
    assert data == {
        "run_count": 2,
        "skipped_only": [{"classname": "t", "name": "s"}],
        "tests": [
            {
                "rank": 1,
                "classname": "t",
                "name": "x",
                "classification": "newly_regressed",
                "passed": 1,
                "failed": 1,
                "skipped": 0,
                "pass_rate": "1/2",
                "flakiness": "0/1",
                "duration_p95": "0.25",
                "history": "PF",
            }
        ],
    }


def test_markdown_output_and_escaping():
    document = suite(case("a|b&#10;c", FAIL), case("s", SKIP))
    lines = jf.render_markdown(jf.analyze_runs([document])).splitlines()
    assert lines[6] == (
        "| 1 | t.a\\|b\\\\u000ac | stable_fail | 0/1 | 0/1 | 1 | 0 | n/a | `F` |"
    )
    assert lines[-3:] == ["## Skipped only", "", "- t.s"]


def bad_reports():
    good = jf.analyze_runs([suite(case("x"))])
    test = good.tests[0]

    def with_test(**changes):
        return replace(good, tests=(replace(test, **changes),))

    return [
        (None, TypeError),
        (replace(good, run_count=True), TypeError),
        (replace(good, run_count=0), ValueError),
        (replace(good, run_count=jf.MAX_RUNS + 1), ValueError),
        (replace(good, tests=[test]), TypeError),
        (replace(good, tests=(None,)), TypeError),
        (replace(good, tests=(test, test)), ValueError),
        (replace(good, skipped_only=(["t", "s"],)), TypeError),
        (replace(good, skipped_only=(("t",),)), ValueError),
        (with_test(name=""), ValueError),
        (with_test(name="\ud800"), ValueError),
        (with_test(classname=None), TypeError),
        (with_test(passed=-1), ValueError),
        (with_test(passed=0), ValueError),
        (with_test(failed=1.0), TypeError),
        (with_test(classification="other"), ValueError),
        (with_test(flakiness=0.5), TypeError),
        (with_test(flakiness=Fraction(2)), ValueError),
        (with_test(duration_p95=1.0), TypeError),
        (with_test(duration_p95=Decimal("NaN")), ValueError),
        (with_test(duration_p95=Decimal("-1")), ValueError),
        (with_test(history=None), TypeError),
        (with_test(history=""), ValueError),
        (with_test(history="X"), ValueError),
    ]


@pytest.mark.parametrize("render", [jf.render_json, jf.render_markdown])
@pytest.mark.parametrize("report, error", bad_reports())
def test_render_validation(render, report, error):
    with pytest.raises(error):
        render(report)
