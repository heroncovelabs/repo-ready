import os
import sys
import tempfile
import unittest
from pathlib import Path

from repo_ready.models import FAIL, PASS, WARN, Finding
from repo_ready.repeat import (
    RepeatStartError,
    classify,
    digest_output,
    normalize_output,
    run_repeat,
)

COUNTER_SCRIPT = """\
import os, sys
from pathlib import Path
here = Path(__file__).resolve().parent
counter = here / "counter.txt"
n = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(n + 1))
mode = sys.argv[1]
if mode == "pass":
    print("all good")
    sys.exit(0)
if mode == "fail":
    print("boom")
    sys.exit(3)
if mode == "mixed":
    print("step")
    sys.exit(0 if n == 0 else 1)
if mode == "duration":
    print("Ran 5 tests in 0.%03ds" % (n * 17 + 5))
    print("Time: 1.%02d s" % n)
    sys.exit(0)
if mode == "tmppath":
    print("temp is " + os.environ["TMPDIR"])
    sys.exit(0)
if mode == "substantive":
    print("result value %d" % n)
    sys.exit(0)
if mode == "secret":
    print("RAW-MARKER-XYZ")
    sys.exit(0)
sys.exit(9)
"""


def write_helper(directory: str) -> Path:
    path = Path(directory, "helper.py")
    path.write_text(COUNTER_SCRIPT)
    return path


def run_mode(mode: str, runs: int = 2, source: str | None = None):
    with tempfile.TemporaryDirectory() as tmp:
        helper = write_helper(tmp)
        src = source or tmp
        return run_repeat([sys.executable, str(helper), mode], src, runs)


def ids(report) -> list[str]:
    return [f.id for f in report.findings]


class TestNormalization(unittest.TestCase):
    def test_duration_variants_are_normalized(self) -> None:
        a = normalize_output("collected in 0.42s\nRan 5 tests in 0.012s\nTime: 1.23 s\n123ms")
        b = normalize_output("collected in 9.99s\nRan 5 tests in 0.5s\nTime: 4.00 s\n7ms")
        self.assertEqual(a, b)
        self.assertNotIn("0.42", a)

    def test_line_endings_and_trailing_whitespace(self) -> None:
        self.assertEqual(normalize_output("a  \r\nb\rc\t"), "a\nb\nc")

    def test_placeholders_replace_paths(self) -> None:
        out = normalize_output(
            "root /x/copy tmp /x/copy/../t",
            [("/x/copy", "<REPO>"), ("/x/copy/../t", "<TMPDIR>")],
        )
        self.assertEqual(out, "root <REPO> tmp <TMPDIR>")

    def test_digest_is_hex_sha256(self) -> None:
        digest = digest_output("hello")
        self.assertEqual(len(digest), 64)
        int(digest, 16)

    def test_substantive_difference_changes_digest(self) -> None:
        self.assertNotEqual(digest_output("result 1"), digest_output("result 2"))


class TestClassify(unittest.TestCase):
    def test_all_zero_matching(self) -> None:
        findings = classify([0, 0], ["d", "d"])
        self.assertEqual([f.id for f in findings], ["repeat.consistency_observed"])
        self.assertEqual(findings[0].severity, PASS)
        self.assertIn("does not prove determinism", findings[0].message)

    def test_all_fail(self) -> None:
        findings = classify([3, 3], ["d", "d"])
        self.assertEqual([f.id for f in findings], ["repeat.tests_failed"])
        self.assertEqual(findings[0].severity, FAIL)

    def test_mixed_status(self) -> None:
        self.assertIn("repeat.nondeterministic_status", [f.id for f in classify([0, 1], ["d", "d"])])

    def test_output_only_difference_is_warning(self) -> None:
        findings = classify([0, 0], ["a", "b"])
        self.assertEqual([(f.id, f.severity) for f in findings], [("repeat.nondeterministic_output", WARN)])


class TestScenarios(unittest.TestCase):
    def test_all_pass(self) -> None:
        report = run_mode("pass", runs=3)
        self.assertEqual(report.exit_codes, (0, 0, 0))
        self.assertEqual(ids(report), ["repeat.consistency_observed"])

    def test_all_fail(self) -> None:
        report = run_mode("fail")
        self.assertEqual(report.exit_codes, (3, 3))
        self.assertEqual(ids(report), ["repeat.tests_failed"])

    def test_mixed_status(self) -> None:
        report = run_mode("mixed")
        self.assertEqual(report.exit_codes, (0, 1))
        self.assertIn("repeat.tests_failed", ids(report))
        self.assertIn("repeat.nondeterministic_status", ids(report))
        self.assertNotIn("repeat.consistency_observed", ids(report))

    def test_duration_only_variance(self) -> None:
        report = run_mode("duration")
        self.assertEqual(len(set(report.output_digests)), 1)
        self.assertEqual(ids(report), ["repeat.consistency_observed"])

    def test_temp_path_only_variance(self) -> None:
        report = run_mode("tmppath")
        self.assertEqual(len(set(report.output_digests)), 1)
        self.assertEqual(ids(report), ["repeat.consistency_observed"])

    def test_substantive_output_variance(self) -> None:
        report = run_mode("substantive")
        self.assertEqual(len(set(report.output_digests)), 2)
        self.assertEqual(ids(report), ["repeat.nondeterministic_output"])
        self.assertEqual(report.findings[0].severity, WARN)


class TestRunner(unittest.TestCase):
    def test_runs_below_two_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for value in (1, 0, -1):
                with self.subTest(value=value):
                    with self.assertRaises(ValueError):
                        run_repeat([sys.executable, "-c", "pass"], tmp, value)

    def test_start_failure_is_separate_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RepeatStartError):
                run_repeat([os.path.join(tmp, "no-such-binary-xyz")], tmp, 2)

    def test_source_tree_unmodified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp, "repo")
            src.mkdir()
            Path(src, "a.txt").write_text("alpha")
            Path(src, ".git").mkdir()
            helper = write_helper(tmp)
            before = sorted((p.relative_to(src), p.read_bytes()) for p in src.rglob("*") if p.is_file())
            # Script writes into its cwd (the isolated copy), never the source.
            writer = Path(tmp, "writer.py")
            writer.write_text("open('touched.txt', 'w').write('x')\n")
            run_repeat([sys.executable, str(writer)], src, 2)
            run_repeat([sys.executable, str(helper), "pass"], src, 2)
            after = sorted((p.relative_to(src), p.read_bytes()) for p in src.rglob("*") if p.is_file())
            self.assertEqual(before, after)
            self.assertFalse(Path(src, "touched.txt").exists())

    def test_no_raw_output_or_secret_env_in_report(self) -> None:
        secret = "sentinel-secret-value-7731"
        old = os.environ.get("REPO_READY_TEST_SECRET")
        os.environ["REPO_READY_TEST_SECRET"] = secret
        try:
            report = run_mode("secret")
        finally:
            if old is None:
                del os.environ["REPO_READY_TEST_SECRET"]
            else:
                os.environ["REPO_READY_TEST_SECRET"] = old
        text = repr(report.to_dict()) + repr(report)
        self.assertNotIn("RAW-MARKER-XYZ", text)
        self.assertNotIn(secret, text)
        self.assertEqual(set(report.to_dict()), {"command", "runs", "exit_codes", "output_digests", "findings"})

    def test_findings_are_finding_objects(self) -> None:
        report = run_mode("pass")
        self.assertTrue(all(isinstance(f, Finding) for f in report.findings))


if __name__ == "__main__":
    unittest.main()
