import json
from decimal import Decimal
from fractions import Fraction

import pytest

from repo_ready import junit_flakiness_d25o3_194 as mod

BODIES = {"P": "", "F": "<failure/>", "E": "<error/>", "S": "<skipped/>"}


def case(outcome="P", name="t", time=None, classname="c"):
    attr = "" if time is None else f' time="{time}"'
    return (
        f'<testcase classname="{classname}" name="{name}"{attr}>'
        f"{BODIES[outcome]}</testcase>"
    )


def suite(*cases):
    return f"<testsuite>{''.join(cases)}</testsuite>"


def history(outcomes):
    return mod.aggregate_runs([suite(case(o)) for o in outcomes])


@pytest.mark.parametrize(
    "outcomes, category, flakiness",
    [
        ("P", mod.STABLE_PASS, 0),
        ("PSP", mod.STABLE_PASS, 0),
        ("F", mod.STABLE_FAIL, 0),
        ("FE", mod.STABLE_FAIL, 0),
        ("PF", mod.NEWLY_REGRESSED, 0),
        ("PPSFF", mod.NEWLY_REGRESSED, 0),
        ("FP", mod.FLAKY, 1),
        ("PFP", mod.FLAKY, 1),
        ("PPFPP", mod.FLAKY, Fraction(1, 2)),
    ],
)
def test_transitions(outcomes, category, flakiness):
    (test,) = history(outcomes).tests
    assert (test.category, test.flakiness) == (category, flakiness)
    assert test.skips == outcomes.count("S")
    assert test.pass_rate == Fraction(
        outcomes.count("P"), len(outcomes) - outcomes.count("S")
    )


def test_skipped_only_and_empty_suites():
    report = history("SS")
    assert report.tests == ()
    assert report.skipped_only == (("c", "t"),)
    assert "## Never executed" in mod.render_markdown(report)
    for empty in ("<testsuite/>", "<testsuites/>", "<testsuites><testsuite/></testsuites>"):
        assert mod.parse_junit_xml(empty) == ()
        empty_report = mod.aggregate_runs([empty])
        assert json.loads(mod.render_json(empty_report))["tests"] == []
        assert mod.render_markdown(empty_report).endswith("| --- |\n")


def test_retries_and_duplicates_are_flaky():
    for child in ("flakyFailure", "flakyError"):
        doc = suite(f'<testcase name="t"><{child}/></testcase>')
        (test,) = mod.aggregate_runs([doc]).tests
        assert (test.category, test.flakiness, test.passes) == (mod.FLAKY, 1, 1)
    doc = suite(case("F", time="1"), case("P", time="2"))
    (test,) = mod.aggregate_runs([doc]).tests
    assert (test.category, test.failures, test.duration_p95) == (mod.FLAKY, 1, 3)


@pytest.mark.parametrize("attr", ['status="notrun"', 'result="skipped"', 'result="suppressed"'])
def test_attribute_skips(attr):
    (parsed,) = mod.parse_junit_xml(suite(f'<testcase name="t" {attr}/>'))
    assert parsed.status == mod.SKIPPED


def test_nesting_namespace_and_identity():
    doc = (
        '<testsuites xmlns="urn:x"><testsuite><testsuite>'
        + case(classname="a.b", name="c")
        + "</testsuite>"
        + case(classname="a", name="b.c")
        + "</testsuite></testsuites>"
    )
    assert [c.name for c in mod.parse_junit_xml(doc)] == ["c", "b.c"]
    assert len(mod.aggregate_runs([doc]).tests) == 2


@pytest.mark.parametrize("count, expected", [(1, 1), (20, 19), (21, 20)])
def test_p95_nearest_rank(count, expected):
    runs = [suite(case(time=str(i))) for i in range(count, 0, -1)]
    assert mod.aggregate_runs(runs).tests[0].duration_p95 == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("0", "0"),
        ("1,234.5", "1234.5"),
        ("1.0E-4", "0.0001"),
        (".5", "0.5"),
        ("100", "100"),
        ("1000000000", "1000000000"),
        ("1e-999999999", "0"),
    ],
)
def test_valid_times(raw, expected):
    report = mod.aggregate_runs([suite(case(time=raw))])
    data = json.loads(mod.render_json(report))
    assert data["tests"][0]["duration_p95"] == expected


@pytest.mark.parametrize(
    "raw",
    ["", " ", "-1", "nan", "inf", "x", "1,23", "1000000000.000000001", "1e999999999"],
)
def test_invalid_times(raw):
    with pytest.raises(mod.JUnitParseError):
        mod.parse_junit_xml(suite(case(time=raw)))


def test_summed_time_limit():
    ok = suite(case(time="999999999"), case(time="1"))
    assert mod.aggregate_runs([ok]).tests[0].duration_p95 == 10**9
    with pytest.raises(mod.JUnitParseError, match="run 0"):
        mod.aggregate_runs([suite(case(time="1000000000"), case(time="1"))])


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-32"])
def test_byte_encodings(encoding):
    assert mod.parse_junit_xml(suite(case(name="é")).encode(encoding))[0].name == "é"


def test_declared_encoding():
    doc = '<?xml version="1.0" encoding="latin-1"?>' + suite(case(name="é"))
    assert mod.parse_junit_xml(doc.encode("latin-1"))[0].name == "é"


ENTITY_DOC = '<!DOCTYPE testsuite [<!ENTITY a "boom">]><testsuite>&a;</testsuite>'


@pytest.mark.parametrize(
    "doc",
    [
        ENTITY_DOC,
        ENTITY_DOC.encode("utf-16"),
        ENTITY_DOC.encode("utf-32-be"),
        '<?xml version="1.0"?><!-- x --><!DOCTYPE testsuite SYSTEM "f"><testsuite/>',
        '<!ENTITY a "b"><testsuite/>',
    ],
)
def test_rejects_dtd_and_entities(doc):
    with pytest.raises(mod.JUnitParseError, match="DOCTYPE"):
        mod.parse_junit_xml(doc)


def test_declaration_text_in_comment_or_cdata_is_harmless():
    doc = (
        "<testsuite><!-- <!DOCTYPE x> -->"
        "<system-out><![CDATA[<!ENTITY a>]]></system-out></testsuite>"
    )
    assert mod.parse_junit_xml(doc) == ()


@pytest.mark.parametrize(
    "doc",
    [
        "",
        "  ",
        b"",
        "<testsuite>",
        "<html/>",
        "<testsuites><testcase name='t'/></testsuites>",
        "<testsuite><x><testcase name='t'/></x></testsuite>",
        "<testsuite><testcase/></testsuite>",
        "<testsuite><testcase name=' '/></testsuite>",
        "<testsuite name='\ud800'/>",
        b"\xff\xff<",
        b'<?xml version="1.0" encoding="nope"?><testsuite/>',
    ],
)
def test_malformed_documents(doc):
    with pytest.raises(mod.JUnitParseError):
        mod.parse_junit_xml(doc)


def test_argument_errors():
    for bad in (None, 1, bytearray(b"<testsuite/>")):
        with pytest.raises(TypeError):
            mod.parse_junit_xml(bad)
    for bad in (None, "<testsuite/>", b"<testsuite/>", {"<testsuite/>"}, [None]):
        with pytest.raises(TypeError):
            mod.aggregate_runs(bad)
    with pytest.raises(ValueError):
        mod.aggregate_runs([])
    for render in (mod.render_json, mod.render_markdown):
        with pytest.raises(TypeError):
            render(None)


def summary(**changes):
    values = dict(
        classname="c",
        name="t",
        category=mod.FLAKY,
        passes=1,
        failures=0,
        skips=0,
        flakiness=Fraction(1),
        duration_p95=None,
    )
    return mod.TestSummary(**{**values, **changes})


@pytest.mark.parametrize(
    "changes, error",
    [
        ({"classname": None}, TypeError),
        ({"name": " "}, ValueError),
        ({"category": 1}, TypeError),
        ({"category": "other"}, ValueError),
        ({"passes": True}, TypeError),
        ({"failures": -1}, ValueError),
        ({"passes": 0}, ValueError),
        ({"flakiness": 0.5}, TypeError),
        ({"flakiness": Fraction(-1, 2)}, ValueError),
        ({"flakiness": Fraction(3, 2)}, ValueError),
        ({"duration_p95": 1.0}, TypeError),
        ({"duration_p95": Decimal("-1")}, ValueError),
        ({"duration_p95": Decimal("NaN")}, ValueError),
    ],
)
def test_summary_validation(changes, error):
    with pytest.raises(error):
        summary(**changes)


@pytest.mark.parametrize(
    "args, error",
    [
        (("c", "t", 1), TypeError),
        (("c", "t", "other"), ValueError),
        (("c", "", mod.PASSED), ValueError),
        (("c", "t", mod.PASSED, 1), TypeError),
        (("c", "t", mod.PASSED, None, 1), TypeError),
    ],
)
def test_case_result_validation(args, error):
    with pytest.raises(error):
        mod.TestCaseResult(*args)


@pytest.mark.parametrize(
    "args, error",
    [
        ((0, ()), ValueError),
        ((True, ()), TypeError),
        ((1, []), TypeError),
        ((1, (None,)), TypeError),
        ((1, (), (("c",),)), TypeError),
        ((1, (), (("c", ""),)), ValueError),
        ((1, (summary(),), (("c", "t"),)), ValueError),
        ((1, (summary(failures=1),)), ValueError),
    ],
)
def test_report_validation(args, error):
    with pytest.raises(error):
        mod.TriageReport(*args)


def test_ranked_deterministic_output():
    first = suite(case("P", "flip"), case("F", "bad"), case("P", "reg"), case("P", "ok"))
    second = suite(case("F", "flip"), case("F", "bad"), case("F", "reg"), case("P", "ok"))
    third = suite(case("P", "flip"), case("F", "bad"), case("F", "reg"), case("P", "ok"))
    report = mod.aggregate_runs([first, second, third])
    text = mod.render_json(report)
    data = json.loads(text)
    assert [t["name"] for t in data["tests"]] == ["flip", "bad", "reg", "ok"]
    assert data["tests"][2]["pass_rate"] == "1/3"
    assert data["tests"][3]["flakiness"] == "0/1"
    assert text == mod.render_json(mod.aggregate_runs((first, second, third)))
    assert "| 1 | c | flip | flaky | 1/1 | 1 | 2 | 0 | 2/3 | - |" in (
        mod.render_markdown(report)
    )


def test_markdown_escaping():
    report = mod.TriageReport(1, (summary(name="a|b\n<c>"),))
    assert "a\\|b\\\\n&lt;c&gt;" in mod.render_markdown(report)
