import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.cli import main
from repo_ready.models import FAIL, PASS, SKIP, WARN, Finding, Report
from repo_ready.report import FORMATS, render, render_sarif


def sample_report() -> Report:
    return Report(
        projects=("pkg/a",),
        test_commands=("python -m pytest -q",),
        findings=(
            Finding("lock.missing", WARN, "no lockfile", ("pkg/b/pyproject.toml",)),
            Finding("deps.unpinned", FAIL, "unpinned dependency", ("z.txt", "a.txt")),
            Finding("tests.found", PASS, "tests detected"),
            Finding("repeat.skipped", SKIP, "repeat not run"),
        ),
    )


class TestSarifStructure(unittest.TestCase):
    def test_format_registered(self) -> None:
        self.assertIn("sarif", FORMATS)

    def test_top_level_log(self) -> None:
        log = json.loads(render_sarif(sample_report()))
        self.assertEqual(log["version"], "2.1.0")
        self.assertIn("sarif-2.1.0", log["$schema"])
        self.assertEqual(len(log["runs"]), 1)
        driver = log["runs"][0]["tool"]["driver"]
        self.assertEqual(driver["name"], "repo-ready")

    def test_rules_and_results(self) -> None:
        run = json.loads(render_sarif(sample_report()))["runs"][0]
        rule_ids = [rule["id"] for rule in run["tool"]["driver"]["rules"]]
        self.assertEqual(rule_ids, sorted(set(rule_ids)))
        self.assertEqual(
            set(rule_ids), {"deps.unpinned", "lock.missing", "tests.found", "repeat.skipped"}
        )
        for result in run["results"]:
            self.assertIn(result["ruleId"], rule_ids)
            self.assertIn("text", result["message"])

    def test_severity_mapping(self) -> None:
        results = json.loads(render_sarif(sample_report()))["runs"][0]["results"]
        levels = {r["ruleId"]: r["level"] for r in results}
        self.assertEqual(levels["deps.unpinned"], "error")
        self.assertEqual(levels["lock.missing"], "warning")
        self.assertEqual(levels["tests.found"], "note")
        self.assertEqual(levels["repeat.skipped"], "note")

    def test_evidence_becomes_artifact_uris(self) -> None:
        results = json.loads(render_sarif(sample_report()))["runs"][0]["results"]
        by_rule = {r["ruleId"]: r for r in results}
        uris = [
            loc["physicalLocation"]["artifactLocation"]["uri"]
            for loc in by_rule["deps.unpinned"]["locations"]
        ]
        self.assertEqual(uris, ["a.txt", "z.txt"])
        self.assertEqual(
            by_rule["lock.missing"]["locations"][0]["physicalLocation"]["artifactLocation"][
                "uri"
            ],
            "pkg/b/pyproject.toml",
        )
        self.assertNotIn("locations", by_rule["tests.found"])

    def test_empty_findings(self) -> None:
        log = json.loads(render_sarif(Report()))
        run = log["runs"][0]
        self.assertEqual(log["version"], "2.1.0")
        self.assertEqual(run["results"], [])
        self.assertEqual(run["tool"]["driver"]["rules"], [])


class TestSarifDeterminism(unittest.TestCase):
    def test_repeatable(self) -> None:
        self.assertEqual(render_sarif(sample_report()), render_sarif(sample_report()))

    def test_input_order_does_not_matter(self) -> None:
        findings = sample_report().findings
        self.assertEqual(
            render_sarif(Report(findings=findings)),
            render_sarif(Report(findings=tuple(reversed(findings)))),
        )

    def test_no_host_paths_in_output(self) -> None:
        output = render_sarif(sample_report())
        self.assertNotIn(str(Path.cwd()), output)

    def test_render_dispatch(self) -> None:
        report = sample_report()
        self.assertEqual(render(report, "sarif"), render_sarif(report))


class TestCliSarif(unittest.TestCase):
    def test_check_format_sarif(self) -> None:
        with tempfile.TemporaryDirectory() as repo:
            Path(repo, "pyproject.toml").write_text(
                '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = []\n',
                encoding="utf-8",
            )
            Path(repo, "requirements.lock").write_text("", encoding="utf-8")
            Path(repo, "tests").mkdir()
            Path(repo, "tests", "test_ok.py").write_text(
                "import unittest\n\n\nclass T(unittest.TestCase):\n"
                "    def test_ok(self):\n        self.assertTrue(True)\n",
                encoding="utf-8",
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main(["check", repo, "--format", "sarif"])
        self.assertEqual(code, 0, stderr.getvalue())
        log = json.loads(stdout.getvalue())
        self.assertEqual(log["version"], "2.1.0")
        self.assertEqual(log["runs"][0]["tool"]["driver"]["name"], "repo-ready")


if __name__ == "__main__":
    unittest.main()
