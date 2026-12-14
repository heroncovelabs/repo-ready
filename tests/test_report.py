import json
import unittest

from repo_ready.models import FAIL, PASS, SKIP, WARN, Finding, RepeatResult, Report
from repo_ready.report import exit_code, render, render_json, render_markdown, render_text


def sample_report() -> Report:
    return Report(
        projects=("pkg/b", "pkg/a", "pkg\\a"),
        test_commands=("python -m pytest -q", "make test"),
        findings=(
            Finding("lock.missing", WARN, "no lockfile", ("pkg/b/pyproject.toml",)),
            Finding("deps.unpinned", FAIL, "unpinned dependency", ("z.txt", "a.txt")),
            Finding("tests.found", PASS, "tests detected"),
        ),
        repeat=RepeatResult(command="python -m pytest -q", runs=3, passed=2, failed=1),
        contract={"verify": "python -m pytest -q"},
    )


class TestModels(unittest.TestCase):
    def test_schema_version(self) -> None:
        self.assertEqual(Report().schema_version, "0.1")

    def test_deterministic_sorting(self) -> None:
        report = sample_report()
        self.assertEqual(
            [f.id for f in report.findings], ["deps.unpinned", "lock.missing", "tests.found"]
        )
        self.assertEqual(report.findings[0].evidence, ("a.txt", "z.txt"))
        self.assertEqual(report.projects, ("pkg/a", "pkg/b"))
        self.assertEqual(report.test_commands, ("make test", "python -m pytest -q"))

    def test_input_order_does_not_matter(self) -> None:
        findings = sample_report().findings
        self.assertEqual(
            render_json(Report(findings=findings)),
            render_json(Report(findings=tuple(reversed(findings)))),
        )

    def test_rejects_host_paths(self) -> None:
        for path in ("/etc/passwd", "C:\\repo\\x.py", "../outside"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    Finding("x", WARN, "m", (path,))
                with self.assertRaises(ValueError):
                    Report(projects=(path,))

    def test_rejects_unknown_severity(self) -> None:
        with self.assertRaises(ValueError):
            Finding("x", "INFO", "m")

    def test_status(self) -> None:
        cases = [
            ((), PASS),
            ((PASS,), PASS),
            ((SKIP,), SKIP),
            ((PASS, SKIP), PASS),
            ((PASS, WARN), WARN),
            ((WARN, FAIL, SKIP), FAIL),
        ]
        for severities, expected in cases:
            with self.subTest(severities=severities):
                findings = tuple(Finding(f"f{i}", s, "m") for i, s in enumerate(severities))
                self.assertEqual(Report(findings=findings).status, expected)

    def test_repeat_flaky(self) -> None:
        self.assertTrue(RepeatResult("t", 3, 2, 1).flaky)
        self.assertFalse(RepeatResult("t", 3, 3, 0).flaky)


class TestExitCode(unittest.TestCase):
    def test_mapping(self) -> None:
        cases = [((), 0), ((PASS,), 0), ((SKIP,), 0), ((PASS, SKIP), 0), ((WARN,), 1), ((FAIL,), 1)]
        for severities, expected in cases:
            with self.subTest(severities=severities):
                findings = tuple(Finding(f"f{i}", s, "m") for i, s in enumerate(severities))
                self.assertEqual(exit_code(Report(findings=findings)), expected)


class TestRenderers(unittest.TestCase):
    def test_json_is_single_document(self) -> None:
        data = json.loads(render_json(sample_report()))
        self.assertEqual(data["schema_version"], "0.1")
        self.assertEqual(data["status"], FAIL)
        self.assertEqual(data["projects"], ["pkg/a", "pkg/b"])
        self.assertEqual(
            [f["id"] for f in data["findings"]], ["deps.unpinned", "lock.missing", "tests.found"]
        )
        self.assertEqual(data["repeat"]["failed"], 1)
        self.assertEqual(data["contract"], {"verify": "python -m pytest -q"})

    def test_json_empty_report(self) -> None:
        data = json.loads(render_json(Report()))
        self.assertIsNone(data["repeat"])
        self.assertIsNone(data["contract"])
        self.assertEqual(data["findings"], [])

    def test_renderers_show_equivalent_data(self) -> None:
        report = sample_report()
        expected = [
            "FAIL",
            "pkg/a",
            "pkg/b",
            "make test",
            "deps.unpinned",
            "unpinned dependency",
            "a.txt",
            "pkg/b/pyproject.toml",
            "verify",
        ]
        for renderer in (render_text, render_markdown, render_json):
            output = renderer(report)
            with self.subTest(renderer=renderer.__name__):
                for item in expected:
                    self.assertIn(item, output)
        self.assertIn("2/3 passed", render_text(report))
        self.assertIn("2/3 passed", render_markdown(report))

    def test_text_finding_order(self) -> None:
        output = render_text(sample_report())
        self.assertLess(output.index("deps.unpinned"), output.index("lock.missing"))
        self.assertLess(output.index("lock.missing"), output.index("tests.found"))

    def test_markdown_structure(self) -> None:
        output = render_markdown(sample_report())
        self.assertTrue(output.startswith("# repo-ready report\n"))
        self.assertIn("| FAIL | `deps.unpinned` |", output)

    def test_render_dispatch(self) -> None:
        report = sample_report()
        self.assertEqual(render(report, "text"), render_text(report))
        self.assertEqual(render(report, "markdown"), render_markdown(report))
        self.assertEqual(render(report, "json"), render_json(report))
        with self.assertRaises(ValueError):
            render(report, "yaml")


if __name__ == "__main__":
    unittest.main()
