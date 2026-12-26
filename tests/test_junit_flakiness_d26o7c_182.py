import json
import unittest
from fractions import Fraction

from repo_ready import junit_flakiness_d26o7c_182 as jf


def report(*cases: str) -> str:
    body = "".join(cases)
    return f'<testsuites><testsuite name="s" tests="{len(cases)}">{body}</testsuite></testsuites>'


def passed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{time}"/>'


def failed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{time}"><failure message="x"/></testcase>'


def errored(name: str) -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="0.1"><error message="x"/></testcase>'


def skipped(name: str) -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="0"><skipped/></testcase>'


def by_id(stats):
    return {s.test_id: s for s in stats}


class TestParse(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        results = jf.parse_junit_xml(
            report(passed("a", "1.5"), failed("b"), errored("c"), skipped("d"))
        )
        self.assertEqual(
            [(r.test_id, r.outcome) for r in results],
            [
                ("pkg.T::a", jf.PASS),
                ("pkg.T::b", jf.FAIL),
                ("pkg.T::c", jf.FAIL),
                ("pkg.T::d", jf.SKIP),
            ],
        )
        self.assertEqual(results[0].duration, 1.5)

    def test_single_testsuite_root_and_bytes(self) -> None:
        xml = b'<?xml version="1.0" encoding="utf-8"?><testsuite><testcase name="t"/></testsuite>'
        results = jf.parse_junit_xml(xml)
        self.assertEqual(results, [jf.TestResult("t", jf.PASS, 0.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(jf.parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(jf.parse_junit_xml(report()), [])
        stats = jf.analyze_reports([report(), "<testsuites/>"])
        self.assertEqual(stats, [])
        self.assertEqual(json.loads(jf.to_json(stats))["tests"], [])
        self.assertIn("_No test cases found._", jf.to_markdown(stats))

    def test_rejects_entity_declaration(self) -> None:
        xml = (
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite><testcase name=\"&lol;\"/></testsuite></testsuites>"
        )
        with self.assertRaises(jf.UnsafeXMLError):
            jf.parse_junit_xml(xml)

    def test_rejects_external_entity(self) -> None:
        xml = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuites><testsuite><testcase name=\"&xxe;\"/></testsuite></testsuites>"
        )
        with self.assertRaises(jf.UnsafeXMLError):
            jf.parse_junit_xml(xml)

    def test_rejects_bare_doctype_and_utf16(self) -> None:
        xml = '<?xml version="1.0" encoding="utf-16"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaises(jf.UnsafeXMLError):
            jf.parse_junit_xml(xml.encode("utf-16"))

    def test_malformed_input(self) -> None:
        for xml in ("<testsuites>", "<other/>", '<testsuite><testcase name="t" time="abc"/></testsuite>'):
            with self.subTest(xml=xml), self.assertRaises(jf.JUnitParseError):
                jf.parse_junit_xml(xml)


class TestClassify(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            report(passed("ok"), failed("bad"), passed("reg"), passed("flip"), failed("fixed")),
            report(passed("ok"), failed("bad"), passed("reg"), failed("flip"), failed("fixed")),
            report(passed("ok"), failed("bad"), failed("reg"), passed("flip"), passed("fixed")),
            report(passed("ok"), failed("bad"), failed("reg"), failed("flip"), passed("fixed")),
        ]
        stats = by_id(jf.analyze_reports(runs))
        self.assertEqual(stats["pkg.T::ok"].status, jf.STABLE_PASS)
        self.assertEqual(stats["pkg.T::bad"].status, jf.STABLE_FAIL)
        self.assertEqual(stats["pkg.T::reg"].status, jf.NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.T::flip"].status, jf.FLAKY)
        self.assertEqual(stats["pkg.T::fixed"].status, jf.FLAKY)

        flip = stats["pkg.T::flip"]
        self.assertEqual(flip.pass_rate, Fraction(1, 2))
        self.assertEqual(flip.flakiness, Fraction(1))
        self.assertEqual((flip.passes, flip.failures), (2, 2))
        self.assertEqual(stats["pkg.T::reg"].flakiness, Fraction(1, 3))
        self.assertEqual(stats["pkg.T::ok"].pass_rate, Fraction(1))
        self.assertEqual(stats["pkg.T::bad"].pass_rate, Fraction(0))

    def test_order_matters(self) -> None:
        regressed = jf.analyze_reports([report(passed("t")), report(failed("t"))])
        recovered = jf.analyze_reports([report(failed("t")), report(passed("t"))])
        self.assertEqual(regressed[0].status, jf.NEWLY_REGRESSED)
        self.assertEqual(recovered[0].status, jf.FLAKY)

    def test_skipped_runs_are_ignored(self) -> None:
        runs = [report(passed("t"), skipped("s")), report(skipped("t"), skipped("s")), report(failed("t"))]
        stats = by_id(jf.analyze_reports(runs))
        t = stats["pkg.T::t"]
        self.assertEqual(t.status, jf.NEWLY_REGRESSED)
        self.assertEqual((t.runs_seen, t.skips), (3, 1))
        self.assertEqual(t.pass_rate, Fraction(1, 2))
        s = stats["pkg.T::s"]
        self.assertEqual(s.status, jf.SKIPPED)
        self.assertIsNone(s.pass_rate)
        self.assertEqual(s.duration_p95, 0.0)

    def test_absent_and_duplicate_cases(self) -> None:
        runs = [report(passed("t")), report(passed("other")), report(passed("t"), failed("t"))]
        t = by_id(jf.analyze_reports(runs))["pkg.T::t"]
        self.assertEqual(t.runs_seen, 2)
        self.assertEqual(t.status, jf.NEWLY_REGRESSED)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [report(passed("t", str(i))) for i in range(1, 21)]
        runs.append(report(skipped("t")))
        self.assertEqual(jf.analyze_reports(runs)[0].duration_p95, 19.0)
        single = jf.analyze_reports([report(passed("t", "2.5"))])
        self.assertEqual(single[0].duration_p95, 2.5)


class TestOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            report(passed("b"), failed("a"), passed("c"), failed("d|x")),
            report(failed("b"), failed("a"), passed("c"), failed("d|x")),
            report(passed("b"), failed("a"), passed("c"), passed("d|x")),
        ]

    def test_ranking(self) -> None:
        stats = jf.analyze_reports(self.runs)
        self.assertEqual(
            [s.test_id for s in stats],
            ["pkg.T::b", "pkg.T::d|x", "pkg.T::a", "pkg.T::c"],
        )

    def test_json_is_deterministic(self) -> None:
        stats = jf.analyze_reports(self.runs)
        rendered = jf.to_json(stats)
        self.assertEqual(rendered, jf.to_json(list(reversed(stats))))
        data = json.loads(rendered)
        self.assertEqual(data["summary"]["flaky"], 2)
        self.assertEqual(data["summary"]["stable_fail"], 1)
        self.assertEqual(data["summary"]["stable_pass"], 1)
        first = data["tests"][0]
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["pass_rate_exact"], "2/3")
        self.assertEqual(first["pass_rate"], 0.666667)
        self.assertEqual(rendered, json.dumps(data, indent=2, sort_keys=True))

    def test_markdown_table(self) -> None:
        md = jf.to_markdown(jf.analyze_reports(self.runs))
        lines = md.splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Status |"))
        self.assertEqual(len(lines), 6)
        self.assertIn("| 1 | pkg.T::b | flaky | 66.67% (2/3) | 1 | 1.00 | 3 | 0.100 |", md)
        self.assertIn("pkg.T::d\\|x", md)


if __name__ == "__main__":
    unittest.main()
