import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.e2e_onboarding_pipeline import (
    BADGE_FILENAME,
    BUNDLE_FILENAMES,
    HTML_FILENAME,
    PATCH_FILENAME,
    REPORT_FILENAME,
    build_onboarding_bundle,
    main,
    write_onboarding_bundle,
)
from repo_ready.ormas_onboarding_brief import BRIEF_FILENAME

PYPROJECT = '[project]\nname = "demo"\n'


class PipelineTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.root = self.base / "demo-repo"
        self.root.mkdir()
        self.out = self.base / "bundle"

    def write(self, name: str, content: str = "") -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def python_project(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.write("requirements.txt", "requests\n")
        self.write("tests/test_demo.py", "def test_ok():\n    assert True\n")

    def snapshot(self) -> dict[str, bytes]:
        return {
            str(path.relative_to(self.root)): path.read_bytes()
            for path in sorted(self.root.rglob("*"))
            if path.is_file()
        }


class TestBuildOnboardingBundle(PipelineTestCase):
    def test_bundle_holds_every_file_in_order(self) -> None:
        self.python_project()
        bundle = build_onboarding_bundle(self.root)
        self.assertEqual(tuple(bundle), BUNDLE_FILENAMES)
        self.assertEqual(
            BUNDLE_FILENAMES,
            (REPORT_FILENAME, BRIEF_FILENAME, BADGE_FILENAME, PATCH_FILENAME, HTML_FILENAME),
        )
        self.assertTrue(all(isinstance(content, str) for content in bundle.values()))

    def test_report_combines_audit_and_brief(self) -> None:
        self.python_project()
        report = json.loads(build_onboarding_bundle(self.root)[REPORT_FILENAME])
        self.assertIn(report["grade"], "ABCDF")
        self.assertEqual(
            [check["name"] for check in report["checks"]],
            ["license", "hygiene", "lockfiles", "docs", "gitignore", "ci-workflows"],
        )
        self.assertEqual(report["brief"]["verify_command"], "pytest -q")
        self.assertTrue(report["brief"]["ready"])

    def test_brief_markdown(self) -> None:
        self.python_project()
        brief = build_onboarding_bundle(self.root, visibility="private", graded=True)[BRIEF_FILENAME]
        self.assertTrue(brief.startswith("# ORMAS onboarding brief\n"))
        self.assertIn("- Repository: private repo", brief)
        self.assertIn("- Mode: Graded", brief)
        self.assertIn("`pytest -q`", brief)

    def test_badge_shows_rounded_score(self) -> None:
        self.python_project()
        bundle = build_onboarding_bundle(self.root)
        score = json.loads(bundle[REPORT_FILENAME])["score"]
        badge = bundle[BADGE_FILENAME]
        self.assertTrue(badge.startswith("<svg "))
        self.assertIn(f">{int(score + 0.5)}/100</text>", badge)
        self.assertIn("Ormas Ready", badge)

    def test_patch_fixes_python_gaps(self) -> None:
        self.python_project()
        patch = build_onboarding_bundle(self.root)[PATCH_FILENAME]
        self.assertIn("diff --git a/pyproject.toml b/pyproject.toml", patch)
        self.assertIn("diff --git a/.gitignore b/.gitignore", patch)
        self.assertIn("diff --git a/requirements.txt b/requirements.txt", patch)

    def test_html_scorecard_lists_fix_steps(self) -> None:
        self.python_project()
        page = build_onboarding_bundle(self.root)[HTML_FILENAME]
        self.assertTrue(page.startswith("<!DOCTYPE html>"))
        self.assertIn("<h1>demo-repo</h1>", page)
        self.assertIn("<details", page)
        self.assertIn("Add a LICENSE file", page)

    def test_html_escapes_repository_name(self) -> None:
        root = self.base / "a&b"
        root.mkdir()
        page = build_onboarding_bundle(root)[HTML_FILENAME]
        self.assertIn("<h1>a&amp;b</h1>", page)

    def test_non_python_repo_gets_empty_patch(self) -> None:
        self.write("README.md", "# demo\n")
        bundle = build_onboarding_bundle(self.root)
        self.assertEqual(bundle[PATCH_FILENAME], "")

    def test_empty_repo_is_blocked_but_bundled(self) -> None:
        bundle = build_onboarding_bundle(self.root)
        report = json.loads(bundle[REPORT_FILENAME])
        self.assertFalse(report["brief"]["ready"])
        self.assertIn("- Status: blocked", bundle[BRIEF_FILENAME])
        self.assertEqual(bundle[PATCH_FILENAME], "")
        self.assertIn(f">{int(report['score'] + 0.5)}/100</text>", bundle[BADGE_FILENAME])

    def test_deterministic(self) -> None:
        self.python_project()
        self.assertEqual(build_onboarding_bundle(self.root), build_onboarding_bundle(self.root))

    def test_repository_is_not_modified(self) -> None:
        self.python_project()
        before = self.snapshot()
        build_onboarding_bundle(self.root)
        self.assertEqual(self.snapshot(), before)

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_onboarding_bundle(self.base / "missing")

    def test_file_root_raises(self) -> None:
        self.write("file.txt", "x")
        with self.assertRaises(NotADirectoryError):
            build_onboarding_bundle(self.root / "file.txt")

    def test_unknown_visibility_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_onboarding_bundle(self.root, visibility="internal")


class TestWriteOnboardingBundle(PipelineTestCase):
    def test_writes_every_file(self) -> None:
        self.python_project()
        paths = write_onboarding_bundle(self.root, self.out)
        self.assertEqual(paths, [self.out / name for name in BUNDLE_FILENAMES])
        bundle = build_onboarding_bundle(self.root)
        for path in paths:
            self.assertEqual(path.read_bytes(), bundle[path.name].encode("utf-8"))

    def test_creates_nested_output_dir(self) -> None:
        out = self.out / "nested" / "deeper"
        write_onboarding_bundle(self.root, out)
        self.assertEqual(sorted(path.name for path in out.iterdir()), sorted(BUNDLE_FILENAMES))

    def test_overwrites_previous_bundle(self) -> None:
        self.out.mkdir()
        (self.out / PATCH_FILENAME).write_text("stale\n", encoding="utf-8")
        (self.out / "keep.txt").write_text("keep\n", encoding="utf-8")
        write_onboarding_bundle(self.root, self.out)
        self.assertEqual((self.out / PATCH_FILENAME).read_text(encoding="utf-8"), "")
        self.assertTrue((self.out / "keep.txt").exists())

    def test_crlf_patch_written_byte_exact(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        (self.root / "requirements.txt").write_bytes(b"requests\r\n")
        write_onboarding_bundle(self.root, self.out)
        patch = (self.out / PATCH_FILENAME).read_bytes()
        self.assertIn(b"+# repo-ready: pin", patch)
        self.assertIn(b" requests\r\n", patch)

    def test_repeated_runs_are_byte_identical(self) -> None:
        self.python_project()
        first = [path.read_bytes() for path in write_onboarding_bundle(self.root, self.out)]
        second = [path.read_bytes() for path in write_onboarding_bundle(self.root, self.out)]
        self.assertEqual(first, second)

    def test_missing_root_writes_nothing(self) -> None:
        with self.assertRaises(NotADirectoryError):
            write_onboarding_bundle(self.base / "missing", self.out)
        self.assertFalse(self.out.exists())


class TestMain(PipelineTestCase):
    def test_cli_writes_bundle_and_prints_paths(self) -> None:
        self.python_project()
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main([str(self.root), "--output-dir", str(self.out), "--graded"])
        self.assertEqual(code, 0)
        self.assertEqual(
            stdout.getvalue().splitlines(), [str(self.out / name) for name in BUNDLE_FILENAMES]
        )
        self.assertIn("- Mode: Graded", (self.out / BRIEF_FILENAME).read_text(encoding="utf-8"))

    def test_cli_missing_root_exits_with_error(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
            main([str(self.base / "missing"), "-o", str(self.out)])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("not a directory", stderr.getvalue())
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
