import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_d25o1_138 as jf


def case(name="t", body="", attrs='classname="C"'):
    return f'<testcase {attrs} name="{name}">{body}</testcase>'


def suite(*cases):
    return "<testsuite>" + "".join(cases) + "</testsuite>"


P = suite(case())
F = suite(case(body="<failure/>"))
S = suite(case(body="<skipped/>"))
R = suite(case(body="<flakyFailure/>"))
EMPTY = "<testsuite/>"


def only(runs):
    (history,) = jf.classify_runs(runs).histories
    return history


@pytest.mark.parametrize(
    "runs, label, rate, flakiness, failures",
    [
        ([P, P], jf.STABLE_PASS, Fraction(1), 0, 0),
        ([F, F], jf.STABLE_FAIL, Fraction(0), 0, 2),
        ([P, P, F], jf.NEWLY_REGRESSED, Fraction(2, 3), 0, 1),
        ([P, F, F], jf.NEWLY_REGRESSED, Fraction(1, 3), 0, 2),
        ([P, S, F], jf.NEWLY_REGRESSED, Fraction(1, 2), 0, 1),
        ([P, EMPTY, F], jf.NEWLY_REGRESSED, Fraction(1, 2), 0, 1),
        ([F, P], jf.FLAKY, Fraction(1, 2), 1, 1),
        ([P, F, P, P], jf.FLAKY, Fraction(3, 4), Fraction(2, 3), 1),
        ([R], jf.FLAKY, Fraction(0), 1, 1),
        ([S, P], jf.STABLE_PASS, Fraction(1), 0, 0),
    ],
)
def test_transitions(runs, label, rate, flakiness, failures):
    history = only(runs)
    assert history.classification == label
    assert history.pass_rate == rate
    assert history.flakiness == flakiness
    assert history.failure_count == failures


def test_skipped_only_is_unexecuted():
    report = jf.classify_runs([S, S])
    assert report.ranked == ()
    (history,) = report.unexecuted
    assert history.classification is None
    assert history.pass_rate is None
    assert history.duration_p95 is None
    assert "## Never executed" in jf.render_markdown(report)
    assert json.loads(jf.render_json(report))["unexecuted"][0]["name"] == "t"


@pytest.mark.parametrize(
    "xml", [EMPTY, "<testsuites/>", "<testsuites><testsuite/></testsuites>"]
)
def test_empty_suites(xml):
    report = jf.classify_runs([xml])
    assert report.histories == ()
    assert json.loads(jf.render_json(report))["tests"] == []
    assert jf.render_markdown(report).endswith("| --- |\n")


def test_missing_outcomes():
    assert only([EMPTY, P]).outcomes == (jf.MISSING, jf.PASSED)


@pytest.mark.parametrize(
    "body, attrs, outcome",
    [
        ("<error/>", "", jf.FAILED),
        ("<rerunFailure/>", "", jf.FAILED),
        ("<rerunError/>", "", jf.FAILED),
        ("<flakyError/>", "", jf.FLAKY_RUN),
        ("", 'status="notrun"', jf.SKIPPED),
        ("", 'status="disabled"', jf.SKIPPED),
        ("<system-out>&lt;!DOCTYPE x&gt;</system-out>", "", jf.PASSED),
        ("<system-out><![CDATA[<!ENTITY x>]]></system-out>", "", jf.PASSED),
    ],
)
def test_case_outcomes(body, attrs, outcome):
    (history,) = jf.parse_junit_run(suite(case(body=body, attrs=attrs)))
    assert history.outcomes == (outcome,)


@pytest.mark.parametrize(
    "bodies, outcome",
    [
        (["", "<failure/>"], jf.FLAKY_RUN),
        (["<skipped/>", "<failure/>"], jf.FAILED),
        (["<skipped/>", ""], jf.PASSED),
        (["<skipped/>", "<skipped/>"], jf.SKIPPED),
    ],
)
def test_duplicates_in_one_run(bodies, outcome):
    xml = suite(*(case(body=body) for body in bodies))
    assert only([xml]).outcomes == (outcome,)


def test_identity_nesting_namespace_and_bom():
    xml = (
        '\ufeff<?xml version="1.0" encoding="utf-16"?><!-- c -->'
        '<testsuites xmlns="urn:x"><testsuite name="A">'
        '<testcase name="t"/><testsuite name="B"><testcase name="t"/>'
        "</testsuite></testsuite></testsuites>"
    )
    assert [h.classname for h in jf.parse_junit_run(xml)] == ["A", "B"]


@pytest.mark.parametrize(
    "xml",
    [
        '<!DOCTYPE testsuite [<!ENTITY a "b">]><testsuite>&a;</testsuite>',
        '<?xml version="1.0"?><!-- x --><!DOCTYPE testsuite><testsuite/>',
        '\ufeff <!DOCTYPE testsuite SYSTEM "file:///x"><testsuite/>',
        '<!ENTITY a "b"><testsuite/>',
    ],
)
def test_declarations_rejected(xml):
    with pytest.raises(jf.UnsafeXMLError):
        jf.classify_runs([xml])


@pytest.mark.parametrize("boms", [2, 3])
def test_declarations_behind_repeated_boms_rejected(boms):
    xml = (
        "\ufeff" * boms
        + '<!DOCTYPE testsuite [<!ENTITY a "b">]>'
        + '<testsuite><testcase name="&a;"/></testsuite>'
    )
    with pytest.raises(jf.UnsafeXMLError):
        jf.parse_junit_run(xml)


@pytest.mark.parametrize(
    "xml",
    [
        "",
        " \n",
        "\ufeff\ufeff",
        "\ufeff\ufeff<testsuite/>",
        "<testsuite>",
        "<!-- open",
        "<html/>",
        '<testsuite><!ENTITY a "b"></testsuite>',
        "<testsuite>\ud800</testsuite>",
        '<testsuites><testcase name="t"/></testsuites>',
        "<testsuite><testcase/></testsuite>",
        suite(case(name="  ")),
    ],
)
def test_invalid_documents(xml):
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_run(xml)


@pytest.mark.parametrize("value", [None, 1, b"<testsuite/>"])
def test_parse_type_errors(value):
    with pytest.raises(TypeError):
        jf.parse_junit_run(value)


@pytest.mark.parametrize("runs", [None, P, b"x", iter([P]), [P, 1], {P}])
def test_runs_type_errors(runs):
    with pytest.raises(TypeError):
        jf.classify_runs(runs)


def test_run_count_limits():
    assert jf.classify_runs([EMPTY] * jf.MAX_RUNS).run_count == jf.MAX_RUNS
    for runs in ([], [EMPTY] * (jf.MAX_RUNS + 1)):
        with pytest.raises(ValueError):
            jf.classify_runs(runs)


def test_document_size_limit(monkeypatch):
    monkeypatch.setattr(jf, "MAX_XML_CHARS", len(EMPTY))
    assert jf.parse_junit_run(EMPTY) == ()
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_run(EMPTY + " ")


def timed(value, body=""):
    return suite(case(body=body, attrs=f'classname="C" time="{value}"'))


@pytest.mark.parametrize(
    "raw, seconds",
    [
        ("0", "0"),
        (" 1.5 ", "1.5"),
        (".5", "0.5"),
        ("2.", "2"),
        ("1,234.5", "1234.5"),
        ("1.5E-3", "0.0015"),
        ("1000000000", "1000000000"),
        ("0." + "1" * 30, "0." + "1" * 30),
    ],
)
def test_valid_times(raw, seconds):
    assert only([timed(raw)]).duration_p95 == Decimal(seconds)


@pytest.mark.parametrize(
    "raw",
    ["", " ", "-1", "nan", "inf", "1,23", "abc", "1e100",
     "1000000000.1", "0." + "1" * 31],
)
def test_invalid_times(raw):
    with pytest.raises(jf.JUnitError):
        jf.parse_junit_run(timed(raw))


@pytest.mark.parametrize("count, expected", [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    runs = [timed(i) for i in range(count, 0, -1)]
    assert only(runs).duration_p95 == expected


def test_skipped_time_ignored():
    assert only([timed("9", "<skipped/>"), timed("1")]).duration_p95 == 1


def test_ranking_and_exact_output():
    def run(a, b, c):
        bodies = {"P": "", "F": "<failure/>"}
        return suite(
            case("a", bodies[a]), case("b", bodies[b]), case("c", bodies[c])
        )

    runs = [run("P", "F", "P"), run("P", "F", "F"), run("P", "F", "P")]
    report = jf.classify_runs(runs)
    assert [h.name for h in report.ranked] == ["c", "b", "a"]
    text = jf.render_json(report)
    assert text == jf.render_json(jf.classify_runs(runs))
    first = json.loads(text)["tests"][0]
    assert first["pass_rate"] == "2/3"
    assert first["flakiness"] == "1/1"
    assert first["duration_p95"] is None
    assert list(first) == sorted(first)
    assert "| 1 | C | c | flaky | 1/1 | 1 | 2/3 | - |" in jf.render_markdown(report)


def test_markdown_escaping_and_duration_format():
    history = jf.TestHistory("a|b", "x\n<y>", (jf.PASSED,), (Decimal("1.500"),))
    text = jf.render_markdown(jf.FlakinessReport(1, (history,)))
    assert r"a\|b | xU+000A\<y\>" in text
    assert "| 1.5 |" in text


@pytest.mark.parametrize("render", [jf.render_json, jf.render_markdown])
@pytest.mark.parametrize("value", [None, "x", {}])
def test_render_type_errors(render, value):
    with pytest.raises(TypeError):
        render(value)


@pytest.mark.parametrize(
    "args, error",
    [
        ((1, "t", ("passed",)), TypeError),
        (("C", 1, ("passed",)), TypeError),
        (("C", " ", ("passed",)), ValueError),
        (("C", "t", ["passed"]), TypeError),
        (("C", "t", (1,)), TypeError),
        (("C", "t", ()), ValueError),
        (("C", "t", ("passed",) * 1001), ValueError),
        (("C", "t", ("ok",)), ValueError),
        (("C", "t", ("passed",), [Decimal(1)]), TypeError),
        (("C", "t", ("passed",), (1.0,)), TypeError),
        (("C", "t", ("passed",), (Decimal("-1"),)), ValueError),
        (("C", "t", ("passed",), (Decimal("NaN"),)), ValueError),
        (("C", "t", ("passed",), (Decimal("1000000001"),)), ValueError),
        (("C", "t", ("passed",), (Decimal("1E-201"),)), ValueError),
        (("C", "t", ("skipped",), (Decimal(1),)), ValueError),
    ],
)
def test_history_validation(args, error):
    with pytest.raises(error):
        jf.TestHistory(*args)


def test_history_limits_accepted():
    jf.TestHistory("", "t", ("passed",) * 1000, (Decimal("1E-200"),))


H = jf.TestHistory("C", "t", ("passed",))


@pytest.mark.parametrize(
    "count, histories, error",
    [
        (True, (), TypeError),
        ("1", (), TypeError),
        (0, (), ValueError),
        (1001, (), ValueError),
        (1, [H], TypeError),
        (1, (None,), TypeError),
        (2, (H,), ValueError),
        (1, (H, H), ValueError),
    ],
)
def test_report_validation(count, histories, error):
    with pytest.raises(error):
        jf.FlakinessReport(count, histories)
