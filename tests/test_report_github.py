import unittest

from repo_ready.models import FAIL, PASS, SKIP, WARN, Finding, Report
from repo_ready.report import FORMATS, render, render_github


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


class TestGitHubFormat(unittest.TestCase):
    def test_format_registered(self) -> None:
        self.assertIn("github", FORMATS)

    def test_render_dispatch(self) -> None:
        report = sample_report()
        self.assertEqual(render(report, "github"), render_github(report))


class TestGitHubAnnotations(unittest.TestCase):
    def test_severity_mapping(self) -> None:
        report = Report(
            findings=(
                Finding("a.fail", FAIL, "m"),
                Finding("b.warn", WARN, "m"),
                Finding("c.pass", PASS, "m"),
                Finding("d.skip", SKIP, "m"),
            )
        )
        lines = render_github(report).splitlines()
        self.assertEqual(
            lines,
            [
                "::error title=a.fail::m",
                "::warning title=b.warn::m",
                "::notice title=c.pass::m",
                "::notice title=d.skip::m",
            ],
        )

    def test_one_annotation_per_evidence_path(self) -> None:
        report = Report(
            findings=(
                Finding("deps.unpinned", FAIL, "unpinned dependency", ("z.txt", "a.txt")),
            )
        )
        self.assertEqual(
            render_github(report).splitlines(),
            [
                "::error file=a.txt,title=deps.unpinned::unpinned dependency",
                "::error file=z.txt,title=deps.unpinned::unpinned dependency",
            ],
        )

    def test_no_evidence_is_title_only(self) -> None:
        report = Report(findings=(Finding("tests.found", PASS, "tests detected"),))
        output = render_github(report)
        self.assertEqual(output, "::notice title=tests.found::tests detected\n")
        self.assertNotIn("file=", output)

    def test_escaping(self) -> None:
        report = Report(
            findings=(
                Finding(
                    "odd:id,100%",
                    WARN,
                    "line one\r\nline two 100%",
                    ("dir/a:b,c%d.txt",),
                ),
            )
        )
        self.assertEqual(
            render_github(report),
            "::warning file=dir/a%3Ab%2Cc%25d.txt,title=odd%3Aid%2C100%25::"
            "line one%0D%0Aline two 100%25\n",
        )

    def test_empty_findings_return_empty_string(self) -> None:
        self.assertEqual(render_github(Report()), "")

    def test_non_empty_output_ends_with_single_newline(self) -> None:
        output = render_github(sample_report())
        self.assertTrue(output.endswith("\n"))
        self.assertFalse(output.endswith("\n\n"))
        self.assertNotIn("\r", output)

    def test_deterministic_finding_and_evidence_order(self) -> None:
        findings = sample_report().findings
        forward = render_github(Report(findings=findings))
        reversed_order = render_github(Report(findings=tuple(reversed(findings))))
        self.assertEqual(forward, reversed_order)
        lines = forward.splitlines()
        self.assertEqual(
            [line.split("title=", 1)[1].split("::", 1)[0] for line in lines],
            [
                "deps.unpinned",
                "deps.unpinned",
                "lock.missing",
                "repeat.skipped",
                "tests.found",
            ],
        )
        self.assertIn("file=a.txt", lines[0])
        self.assertIn("file=z.txt", lines[1])


if __name__ == "__main__":
    unittest.main()