import unittest

from repo_ready.models import FAIL, PASS, WARN, Finding, Report, repo_path


class TestRepoPath(unittest.TestCase):
    def test_rejects_drive_relative(self) -> None:
        for path in ("C:foo/bar", "c:file.txt", "D:"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    repo_path(path)

    def test_rejects_nul(self) -> None:
        for path in ("a\x00b", "\x00", "dir/file\x00.txt"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    repo_path(path)

    def test_rejects_absolute_and_traversal(self) -> None:
        for path in ("/etc/passwd", "C:\\x", "\\\\host\\share\\x", "../a", "a/../b"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    repo_path(path)

    def test_valid_normalization(self) -> None:
        cases = {"": ".", ".": ".", "a/b": "a/b", "a\\b\\c": "a/b/c", "./a//b": "a/b"}
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(repo_path(path), expected)


class TestInvariants(unittest.TestCase):
    def test_finding_normalizes_and_rejects(self) -> None:
        finding = Finding("x", WARN, "m", ("b\\c", "a", "a"))
        self.assertEqual(finding.evidence, ("a", "b/c"))
        with self.assertRaises(ValueError):
            Finding("x", WARN, "m", ("C:foo",))
        with self.assertRaises(ValueError):
            Finding("x", "BAD", "m")

    def test_report_invariants(self) -> None:
        report = Report(
            projects=("b", "a", "a"),
            findings=(Finding("z", PASS, "m"), Finding("a", FAIL, "m")),
        )
        self.assertEqual(report.projects, ("a", "b"))
        self.assertEqual([f.id for f in report.findings], ["a", "z"])
        self.assertEqual(report.status, FAIL)
        with self.assertRaises(ValueError):
            Report(projects=("a\x00",))


if __name__ == "__main__":
    unittest.main()
