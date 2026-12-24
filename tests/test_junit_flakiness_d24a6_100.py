import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_100 import (
    FAIL,
    FLAKY,
    NEWLY_REGRESSED,
    PASS,
    SKIP,
    STABLE_FAIL,
    STABLE_PASS,
    UnsafeXMLError,
    classify_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _report(cases: dict[str, str], times: dict[str, str] | None = None) -> str:
    bodies = {PASS: "", FAIL: "<failure message='boom'/>", SKIP: "<skipped/>"}
    times = times or {}
    rows = "".join(
        f"<testcase classname='pkg.T' name='{name}' time='{times.get(name, '0.1')}'>"
        f"{bodies[outcome]}</testcase>"
        for name, outcome in cases.items()
    )
    return f"<testsuites><testsuite name='s'>{rows}</testsuite></testsuites>"


def _by_id(stats):
    return {s.test_id: s for s in stats}


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = (
            "<testsuites><testsuite name='s'>"
            "<testcase classname='a.B' name='ok' time='1.5'/>"
            "<testcase classname='a.B' name='bad'><failure/></testcase>"
            "<testcase classname='a.B' name='err' time='x'><error/></testcase>"
            "<testcase name='skip'><skipped/></testcase>"
            "</testsuite></testsuites>"
        )
        results = parse_junit_xml(xml)
        self.assertEqual(
            [(r.test_id, r.outcome, r.duration) for r in results],
            [
                ("a.B::ok", PASS, 1.5),
                ("a.B::bad", FAIL, 0.0),
                ("a.B::err", FAIL, 0.0),
                ("skip", SKIP, 0.0),
            ],
        )

    def test_bare_testsuite_root(self) -> None:
        results = parse_junit_xml(b"<testsuite><testcase name='t'/></testsuite>")
        self.assertEqual([r.test_id for r in results], ["t"])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml("<testsuite name='empty' tests='0'/>"), [])

    def test_rejects_entity_payload(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<testsuites><testsuite name='&lol2;'/></testsuites>"
        )
        with self.assertRaises(UnsafeXMLError):
            parse_junit_xml(xml)

    def test_rejects_external_entity_bytes(self) -> None:
        xml = b'<!doctype x [<!entity e SYSTEM "file:///etc/passwd">]><testsuites/>'
        with self.assertRaises(UnsafeXMLError):
            parse_junit_xml(xml)

    def test_rejects_entity_payload_in_utf16(self) -> None:
        xml = (
            '<?xml version="1.0" encoding="utf-16"?>'
            '<!DOCTYPE x [<!ENTITY e "boom">]><testsuite name="&e;"/>'
        ).encode("utf-16")
        with self.assertRaises(UnsafeXMLError):
            parse_junit_xml(xml)

    def test_rejects_malformed_and_foreign_root(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml("<testsuites>")
        with self.assertRaises(ValueError):
            parse_junit_xml("<html/>")


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            parse_junit_xml(_report({"steady": PASS, "broken": FAIL, "regress": PASS, "flap": PASS})),
            parse_junit_xml(_report({"steady": PASS, "broken": FAIL, "regress": PASS, "flap": FAIL})),
            parse_junit_xml(_report({"steady": PASS, "broken": FAIL, "regress": FAIL, "flap": PASS})),
        ]
        stats = _by_id(classify_runs(runs))
        self.assertEqual(stats["pkg.T::steady"].classification, STABLE_PASS)
        self.assertEqual(stats["pkg.T::broken"].classification, STABLE_FAIL)
        self.assertEqual(stats["pkg.T::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.T::flap"].classification, FLAKY)
        self.assertEqual(stats["pkg.T::flap"].flips, 2)
        self.assertEqual(stats["pkg.T::flap"].pass_rate, Fraction(2, 3))
        self.assertEqual(stats["pkg.T::regress"].outcomes, (PASS, PASS, FAIL))

    def test_recovered_test_is_flaky(self) -> None:
        runs = [parse_junit_xml(_report({"t": FAIL})), parse_junit_xml(_report({"t": PASS}))]
        self.assertEqual(classify_runs(runs)[0].classification, FLAKY)

    def test_skipped_runs_are_excluded(self) -> None:
        runs = [
            parse_junit_xml(_report({"t": PASS, "never": SKIP})),
            parse_junit_xml(_report({"t": SKIP, "never": SKIP})),
            parse_junit_xml(_report({"t": FAIL, "never": SKIP})),
        ]
        stats = _by_id(classify_runs(runs))
        self.assertNotIn("pkg.T::never", stats)
        t = stats["pkg.T::t"]
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.skips, 1)
        self.assertEqual(t.pass_rate, Fraction(1, 2))

    def test_duplicate_case_in_run_takes_worst_outcome(self) -> None:
        xml = (
            "<testsuite><testcase name='t'/>"
            "<testcase name='t'><failure/></testcase></testsuite>"
        )
        self.assertEqual(classify_runs([parse_junit_xml(xml)])[0].outcomes, (FAIL,))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            parse_junit_xml(_report({"t": PASS}, {"t": str(seconds)}))
            for seconds in range(1, 21)
        ]
        self.assertEqual(classify_runs(runs)[0].duration_p95, 19.0)
        self.assertEqual(classify_runs(runs[:1])[0].duration_p95, 1.0)

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), [])
        self.assertEqual(classify_runs([parse_junit_xml("<testsuites/>")]), [])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            parse_junit_xml(_report({"a": PASS, "b": FAIL, "c": PASS, "d": FAIL})),
            parse_junit_xml(_report({"a": PASS, "b": FAIL, "c": FAIL, "d": PASS})),
            parse_junit_xml(_report({"a": PASS, "b": FAIL, "c": PASS, "d": FAIL})),
        ]
        self.stats = classify_runs(runs)

    def test_ranking_by_flips_then_failures(self) -> None:
        self.assertEqual(
            [s.test_id for s in self.stats],
            ["pkg.T::d", "pkg.T::c", "pkg.T::b", "pkg.T::a"],
        )

    def test_json_is_deterministic(self) -> None:
        rendered = to_json(self.stats)
        self.assertEqual(rendered, to_json(list(reversed(self.stats))))
        payload = json.loads(rendered)
        self.assertEqual(
            payload["summary"],
            {FLAKY: 2, NEWLY_REGRESSED: 0, STABLE_FAIL: 1, STABLE_PASS: 1},
        )
        first = payload["tests"][0]
        self.assertEqual(first["test_id"], "pkg.T::d")
        self.assertEqual(first["pass_rate"], "1/3")
        self.assertEqual(first["outcomes"], [FAIL, PASS, FAIL])

    def test_markdown_table(self) -> None:
        lines = to_markdown(self.stats).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test |"))
        self.assertEqual(
            lines[2], "| 1 | `pkg.T::d` | flaky | 2 | 2 | 1/3 (33.33%) | 0.100 |"
        )
        self.assertEqual(len(lines), 6)

    def test_markdown_empty(self) -> None:
        self.assertIn("_no executed tests_", to_markdown([]))
        self.assertEqual(json.loads(to_json([]))["tests"], [])


if __name__ == "__main__":
    unittest.main()
