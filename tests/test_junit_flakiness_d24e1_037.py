import json
import unittest

from repo_ready.junit_flakiness_d24e1_037 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    analyze_documents,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def doc(*cases: str) -> str:
    return "<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, t: float = 1.0) -> str:
    return f'<testcase classname="c" name="{name}" time="{t}"/>'


def bad(name: str, t: float = 1.0) -> str:
    return f'<testcase classname="c" name="{name}" time="{t}"><failure/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="c" name="{name}"><skipped/></testcase>'


class TestJUnitFlakiness(unittest.TestCase):
    def by_name(self, docs):
        return {s.name: s for s in analyze_documents(docs)}

    def test_transitions(self):
        docs = [
            doc(ok("a"), bad("b"), ok("f"), ok("n")),
            doc(ok("a"), bad("b"), bad("f"), ok("n")),
            doc(ok("a"), bad("b"), ok("f"), bad("n")),
        ]
        s = self.by_name(docs)
        self.assertEqual(s["c.a"].classification, STABLE_PASS)
        self.assertEqual(s["c.b"].classification, STABLE_FAIL)
        self.assertEqual(s["c.f"].classification, FLAKY)
        self.assertEqual(s["c.n"].classification, NEWLY_REGRESSED)
        self.assertAlmostEqual(s["c.f"].pass_rate, 2 / 3, places=5)

    def test_skipped_excluded(self):
        s = self.by_name([doc(ok("a")), doc(skip("a")), doc(ok("a"))])
        self.assertEqual(s["c.a"].skips, 1)
        self.assertEqual(s["c.a"].pass_rate, 1.0)
        self.assertEqual(s["c.a"].classification, STABLE_PASS)

    def test_empty_suites(self):
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(analyze_documents([]), [])
        self.assertEqual(analyze_documents(["<testsuite/>"]), [])

    def test_p95(self):
        docs = [doc(ok("a", t)) for t in range(1, 21)]
        self.assertEqual(self.by_name(docs)["c.a"].duration_p95_s, 19.0)

    def test_entity_rejected(self):
        evil = '<!DOCTYPE x [<!ENTITY e "boom">]><testsuites>&e;</testsuites>'
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(evil)
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(evil.encode())

    def test_malformed(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<testsuites>")
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<other/>")

    def test_deterministic_output(self):
        docs = [doc(ok("a"), bad("f")), doc(ok("a"), ok("f")), doc(ok("a"), bad("f"))]
        stats = analyze_documents(docs)
        self.assertEqual(stats[0].name, "c.f")
        self.assertEqual(to_json(stats), to_json(analyze_documents(docs)))
        self.assertEqual(json.loads(to_json(stats))[0]["classification"], FLAKY)
        md = to_markdown(stats)
        self.assertTrue(md.startswith("| Test |"))
        self.assertIn("| c.f | flaky | 3 | 2 | 0.3333 | 2 | 1.000 |", md)


if __name__ == "__main__":
    unittest.main()
