import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o4_167 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)

PASS = "<testcase classname='{c}' name='{n}' time='{t}'/>"
FAIL = "<testcase classname='{c}' name='{n}' time='{t}'><failure message='boom'/></testcase>"
ERROR = "<testcase classname='{c}' name='{n}' time='{t}'><error message='oops'/></testcase>"
SKIP = "<testcase classname='{c}' name='{n}' time='{t}'><skipped/></testcase>"

TEMPLATES = {"P": PASS, "F": FAIL, "E": ERROR, "S": SKIP}


def report(**cases: str) -> str:
    """Build a JUnit report; each kwarg maps a test name to 'P', 'F', 'E' or 'S'."""
    body = "".join(
        TEMPLATES[kind].format(c="pkg.mod", n=name, t="0.5") for name, kind in cases.items()
    )
    return f"<testsuites><testsuite name='suite'>{body}</testsuite></testsuites>"


def runs_for(sequences: dict[str, str]) -> list[dict]:
    """Build parsed runs from per-test outcome strings such as {'a': 'PPF'}."""
    length = max(len(seq) for seq in sequences.values())
    return [
        parse_junit_xml(report(**{name: seq[i] for name, seq in sequences.items() if i < len(seq)}))
        for i in range(length)
    ]


class TestParse(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        xml = (
            "<testsuites><testsuite name='s'>"
            "<testcase classname='a.B' name='ok' time='1.25'/>"
            "<testcase classname='a.B' name='bad'><failure/></testcase>"
            "<testcase name='err' time='0'><error/></testcase>"
            "<testcase classname='a.B' name='skip' time='0.0'><skipped/></testcase>"
            "</testsuite></testsuites>"
        )
        results = parse_junit_xml(xml)
        self.assertEqual(results["a.B::ok"].outcome, PASSED)
        self.assertEqual(results["a.B::ok"].duration_s, 1.25)
        self.assertEqual(results["a.B::bad"].outcome, FAILED)
        self.assertEqual(results["a.B::bad"].duration_s, 0.0)
        self.assertEqual(results["err"].outcome, FAILED)
        self.assertEqual(results["a.B::skip"].outcome, SKIPPED)

    def test_single_testsuite_root_and_bytes(self) -> None:
        xml = b"<?xml version='1.0' encoding='utf-8'?><testsuite><testcase name='t'/></testsuite>"
        self.assertEqual(parse_junit_xml(xml)["t"].outcome, PASSED)

    def test_duplicate_case_keeps_most_severe_outcome(self) -> None:
        xml = "<testsuite>" + PASS + FAIL + PASS + "</testsuite>"
        results = parse_junit_xml(xml.format(c="c", n="n", t="1"))
        self.assertEqual(results["c::n"].outcome, FAILED)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml("<testsuites><testsuite name='s'/></testsuites>"), {})

    def test_rejects_entity_declaration(self) -> None:
        payload = (
            "<?xml version='1.0'?>"
            "<!DOCTYPE lolz [<!ENTITY lol 'lol'><!ENTITY lol2 '&lol;&lol;'>]>"
            "<testsuites><testsuite name='&lol2;'/></testsuites>"
        )
        with self.assertRaisesRegex(JUnitParseError, "DOCTYPE/ENTITY"):
            parse_junit_xml(payload)

    def test_rejects_external_entity(self) -> None:
        payload = (
            "<!DOCTYPE x [<!ENTITY xxe SYSTEM 'file:///etc/passwd'>]>"
            "<testsuite name='&xxe;'/>"
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload)

    def test_rejects_bare_doctype(self) -> None:
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<!DOCTYPE testsuites><testsuites/>")

    def test_rejects_malformed_and_invalid_input(self) -> None:
        for bad in (
            "<testsuites>",
            "<html/>",
            "<testsuite><testcase/></testsuite>",
            "<testsuite><testcase name='t' time='abc'/></testsuite>",
            "<testsuite><testcase name='t' time='-1'/></testsuite>",
            "<testsuite><testcase name='t' time='nan'/></testsuite>",
        ):
            with self.subTest(bad=bad), self.assertRaises(JUnitParseError):
                parse_junit_xml(bad)


class TestClassify(unittest.TestCase):
    def summaries(self, sequences: dict[str, str]) -> dict:
        return {s.test_id.split("::")[1]: s for s in classify_runs(runs_for(sequences)).tests}

    def test_multi_run_transitions(self) -> None:
        result = self.summaries(
            {
                "always_ok": "PPPP",
                "always_bad": "FFEF",
                "regressed": "PPFF",
                "regressed_last": "PPPF",
                "flip_flop": "PFPF",
                "recovered": "FFPP",
            }
        )
        self.assertEqual(result["always_ok"].classification, STABLE_PASS)
        self.assertEqual(result["always_bad"].classification, STABLE_FAIL)
        self.assertEqual(result["regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(result["regressed_last"].classification, NEWLY_REGRESSED)
        self.assertEqual(result["flip_flop"].classification, FLAKY)
        self.assertEqual(result["recovered"].classification, FLAKY)
        self.assertEqual(result["flip_flop"].flips, 3)
        self.assertEqual(result["regressed"].flips, 1)
        self.assertEqual(result["always_ok"].flips, 0)

    def test_exact_pass_rates(self) -> None:
        result = self.summaries({"a": "PPF", "b": "PFFF", "c": "PPPP"})
        self.assertEqual(result["a"].pass_rate, Fraction(2, 3))
        self.assertEqual(result["b"].pass_rate, Fraction(1, 4))
        self.assertEqual(result["c"].pass_rate, Fraction(1))

    def test_skips_are_ignored_for_classification(self) -> None:
        result = self.summaries({"a": "PSPS", "b": "PSFS", "c": "SFSP"})
        self.assertEqual(result["a"].classification, STABLE_PASS)
        self.assertEqual(result["a"].skips, 2)
        self.assertEqual(result["a"].pass_rate, Fraction(1))
        self.assertEqual(result["b"].classification, NEWLY_REGRESSED)
        self.assertEqual(result["c"].classification, FLAKY)

    def test_skipped_in_every_run_is_listed_separately(self) -> None:
        report_ = classify_runs(runs_for({"a": "SS", "b": "PP"}))
        self.assertEqual(report_.skipped_only, ("pkg.mod::a",))
        self.assertEqual([s.test_id for s in report_.tests], ["pkg.mod::b"])

    def test_test_missing_from_some_runs(self) -> None:
        runs = runs_for({"a": "PPP", "late": "P"})
        runs[2] = parse_junit_xml(report(a="P", late="F"))
        result = {s.test_id: s for s in classify_runs(runs).tests}
        self.assertEqual(result["pkg.mod::late"].classification, NEWLY_REGRESSED)
        self.assertEqual(result["pkg.mod::late"].executed, 2)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            parse_junit_xml(f"<testsuite><testcase name='t' time='{t}'/></testsuite>")
            for t in range(1, 21)
        ]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95_s, 19.0)
        self.assertEqual(classify_runs(runs[:3]).tests[0].duration_p95_s, 3.0)

    def test_p95_excludes_skipped_runs(self) -> None:
        runs = [
            parse_junit_xml("<testsuite><testcase name='t' time='2'/></testsuite>"),
            parse_junit_xml("<testsuite><testcase name='t' time='99'><skipped/></testcase></testsuite>"),
        ]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95_s, 2.0)

    def test_no_runs_and_empty_runs(self) -> None:
        for runs in ([], [parse_junit_xml("<testsuites/>")]):
            report_ = classify_runs(runs)
            self.assertEqual(report_.tests, ())
            self.assertEqual(report_.skipped_only, ())

    def test_ranked_by_flips_then_failures_then_id(self) -> None:
        report_ = classify_runs(
            runs_for({"ok": "PPPP", "z_flaky": "PFPF", "a_flaky": "FPFP", "fail": "FFFF", "reg": "PPFF"})
        )
        self.assertEqual(
            [s.test_id.split("::")[1] for s in report_.tests],
            ["a_flaky", "z_flaky", "reg", "fail", "ok"],
        )


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = runs_for({"stable": "PPP", "flaky": "PFP", "broken": "FFF", "never": "SSS"})

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(classify_runs(self.runs))
        self.assertEqual(text, render_json(classify_runs(list(self.runs))))
        payload = json.loads(text)
        self.assertEqual(text, json.dumps(payload, sort_keys=True, indent=2) + "\n")
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(payload["skipped_only"], ["pkg.mod::never"])
        self.assertEqual(
            payload["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 1, STABLE_PASS: 1},
        )
        first = payload["tests"][0]
        self.assertEqual(first["test_id"], "pkg.mod::flaky")
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["duration_p95_s"], 0.5)
        self.assertEqual([t["rank"] for t in payload["tests"]], [1, 2, 3])

    def test_markdown_table(self) -> None:
        lines = render_markdown(classify_runs(self.runs)).splitlines()
        self.assertEqual(lines[0], "| Rank | Test | Class | Flips | Failures | Pass rate | p95 (s) |")
        self.assertEqual(lines[2], "| 1 | pkg.mod::flaky | flaky | 2 | 1 | 66.67% (2/3) | 0.500 |")
        self.assertEqual(lines[3], "| 2 | pkg.mod::broken | stable_fail | 0 | 3 | 0.00% (0/3) | 0.500 |")
        self.assertEqual(len(lines), 5)

    def test_markdown_escapes_pipes(self) -> None:
        runs = [parse_junit_xml("<testsuite><testcase name='a|b'/></testsuite>")]
        self.assertIn("| a\\|b |", render_markdown(classify_runs(runs)))

    def test_empty_report_rendering(self) -> None:
        report_ = classify_runs([])
        self.assertIn("_no executed tests_", render_markdown(report_))
        self.assertEqual(json.loads(render_json(report_))["tests"], [])


if __name__ == "__main__":
    unittest.main()
