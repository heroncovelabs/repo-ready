import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from repo_ready.pr_autofix_patcher import (
    CACHE_PATTERNS,
    GITIGNORE_HEADER,
    PIN_NOTE,
    build_autofix_patch,
    render_file_diff,
)

FULL_GITIGNORE = "".join(f"{pattern}\n" for pattern in CACHE_PATTERNS)
_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")


def apply_patch(root: Path, patch: str) -> None:
    """Minimal unified-diff applier for the patches this module emits."""
    for chunk in re.split(r"^(?=diff --git )", patch, flags=re.M):
        if not chunk:
            continue
        lines = chunk.splitlines(keepends=True)
        path = root / lines[0].split(" b/", 1)[1].rstrip("\n")
        old = path.read_bytes().decode("utf-8").splitlines(keepends=True) if path.exists() else []
        new: list[str] = []
        cursor = 0
        for i, line in enumerate(lines):
            match = _HUNK.match(line)
            if match:
                start = int(match.group(1))
                start = start - 1 if match.group(2) != "0" else start
                new.extend(old[cursor:start])
                cursor = start
            elif line.startswith((" ", "-", "+")) and not line.startswith(("--- ", "+++ ")):
                text = line[1:]
                if i + 1 < len(lines) and lines[i + 1].startswith("\\ No newline"):
                    text = text.rstrip("\n")
                if line[0] in " -":
                    cursor += 1
                if line[0] in " +":
                    new.append(text)
        new.extend(old[cursor:])
        path.write_bytes("".join(new).encode("utf-8"))


class PatcherTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, text: str = "") -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))

    def read(self, rel: str) -> str:
        return (self.root / rel).read_bytes().decode("utf-8")

    def fix_ids(self) -> list[str]:
        return [fix["id"] for fix in build_autofix_patch(self.root)["fixes"]]


class TestRenderFileDiff(unittest.TestCase):
    def test_unchanged_content_yields_empty_diff(self) -> None:
        self.assertEqual(render_file_diff("a.txt", "x\n", "x\n"), "")

    def test_new_file_diff_uses_dev_null(self) -> None:
        self.assertEqual(
            render_file_diff("pytest.ini", None, "[pytest]\n"),
            "diff --git a/pytest.ini b/pytest.ini\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/pytest.ini\n"
            "@@ -0,0 +1 @@\n"
            "+[pytest]\n",
        )

    def test_missing_final_newline_is_marked(self) -> None:
        self.assertEqual(
            render_file_diff("f", "a", "a\nb\n"),
            "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1,2 @@\n"
            "-a\n\\ No newline at end of file\n+a\n+b\n",
        )


class TestProjectDetection(PatcherTestCase):
    def test_non_python_repository_gets_no_fixes(self) -> None:
        self.write("package.json", "{}\n")
        self.assertEqual(build_autofix_patch(self.root), {"fixes": [], "patch": ""})

    def test_tests_directory_marks_python_project(self) -> None:
        (self.root / "tests").mkdir()
        self.assertEqual(self.fix_ids(), ["pytest-config", "gitignore-cache"])

    def test_root_must_be_a_directory(self) -> None:
        self.write("file.txt")
        with self.assertRaises(NotADirectoryError):
            build_autofix_patch(self.root / "file.txt")
        with self.assertRaises(NotADirectoryError):
            build_autofix_patch(self.root / "missing")


class TestPytestConfig(PatcherTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write(".gitignore", FULL_GITIGNORE)

    def test_appends_table_to_pyproject(self) -> None:
        self.write("pyproject.toml", '[project]\nname = "x"\n')
        (self.root / "tests").mkdir()
        (fix,) = build_autofix_patch(self.root)["fixes"]
        self.assertEqual((fix["id"], fix["path"], fix["created"]), ("pytest-config", "pyproject.toml", False))
        self.assertEqual(
            fix["diff"],
            "diff --git a/pyproject.toml b/pyproject.toml\n"
            "--- a/pyproject.toml\n"
            "+++ b/pyproject.toml\n"
            "@@ -1,2 +1,6 @@\n"
            " [project]\n"
            ' name = "x"\n'
            "+\n"
            "+[tool.pytest.ini_options]\n"
            '+addopts = "-ra"\n'
            '+testpaths = ["tests"]\n',
        )

    def test_creates_pytest_ini_without_pyproject(self) -> None:
        self.write("setup.py", "")
        (fix,) = build_autofix_patch(self.root)["fixes"]
        self.assertEqual((fix["path"], fix["created"]), ("pytest.ini", True))
        apply_patch(self.root, fix["diff"])
        self.assertEqual(self.read("pytest.ini"), "[pytest]\naddopts = -ra\n")

    def test_existing_configs_suppress_fix(self) -> None:
        cases = {
            "pytest.ini": "",
            ".pytest.ini": "",
            "pyproject.toml": "[tool.pytest.ini_options]\n",
            "tox.ini": "[tox]\n\n[pytest]\naddopts = -q\n",
            "setup.cfg": "[tool:pytest]\n",
        }
        for name, text in cases.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / ".gitignore").write_text(FULL_GITIGNORE, encoding="utf-8")
                (root / "setup.py").write_text("", encoding="utf-8")
                (root / name).write_text(text, encoding="utf-8")
                self.assertEqual(build_autofix_patch(root)["fixes"], [])

    def test_native_tool_pytest_table_counts_as_config(self) -> None:
        self.write("pyproject.toml", "[tool.pytest]\nminversion = '9.0'\n")
        self.assertEqual(self.fix_ids(), [])

    def test_unrelated_sections_do_not_count(self) -> None:
        self.write("setup.cfg", "[metadata]\nname = x\n# [tool:pytest]\n")
        self.write("tox.ini", "[tox]\n")
        self.assertEqual(self.fix_ids(), ["pytest-config"])

    def test_unreadable_pyproject_is_left_alone(self) -> None:
        (self.root / "pyproject.toml").write_bytes(b"\xff\xfe broken")
        self.assertEqual(self.fix_ids(), [])

    def test_pyproject_without_final_newline(self) -> None:
        self.write("pyproject.toml", "[project]")
        patch = build_autofix_patch(self.root)["patch"]
        self.assertIn("-[project]\n\\ No newline at end of file\n+[project]\n", patch)
        apply_patch(self.root, patch)
        self.assertEqual(self.read("pyproject.toml"), '[project]\n\n[tool.pytest.ini_options]\naddopts = "-ra"\n')


class TestGitignoreCache(PatcherTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("setup.py", "")
        self.write("pytest.ini", "[pytest]\n")

    def test_creates_gitignore_when_missing(self) -> None:
        (fix,) = build_autofix_patch(self.root)["fixes"]
        self.assertEqual((fix["id"], fix["path"], fix["created"]), ("gitignore-cache", ".gitignore", True))
        apply_patch(self.root, fix["diff"])
        self.assertEqual(self.read(".gitignore"), GITIGNORE_HEADER + "\n" + FULL_GITIGNORE)

    def test_appends_only_missing_patterns(self) -> None:
        self.write(".gitignore", "/__pycache__\n**/.pytest_cache/\n*.py[cod]\n")
        apply_patch(self.root, build_autofix_patch(self.root)["patch"])
        self.assertEqual(
            self.read(".gitignore"),
            "/__pycache__\n**/.pytest_cache/\n*.py[cod]\n\n" + GITIGNORE_HEADER + "\n.mypy_cache/\n.ruff_cache/\n",
        )

    def test_negation_and_comments_do_not_cover(self) -> None:
        kept = "".join(f"{p}\n" for p in CACHE_PATTERNS if p != ".mypy_cache/")
        self.write(".gitignore", kept + "!.ruff_cache/\n# .mypy_cache/\n")
        patch = build_autofix_patch(self.root)["patch"]
        self.assertIn("+.mypy_cache/\n+.ruff_cache/\n", patch)

    def test_directory_rule_does_not_cover_file_pattern(self) -> None:
        self.write(".gitignore", "".join(f"{p}\n" for p in CACHE_PATTERNS if p != "*.py[cod]") + "*.py[cod]/\n")
        self.assertIn("+*.py[cod]\n", build_autofix_patch(self.root)["patch"])

    def test_preserves_crlf_line_endings(self) -> None:
        self.write(".gitignore", "build/\r\n")
        apply_patch(self.root, build_autofix_patch(self.root)["patch"])
        text = self.read(".gitignore")
        self.assertTrue(text.startswith("build/\r\n\r\n" + GITIGNORE_HEADER + "\r\n"))
        self.assertNotIn("\n", text.replace("\r\n", ""))

    def test_complete_gitignore_needs_no_fix(self) -> None:
        self.write(".gitignore", FULL_GITIGNORE)
        self.assertEqual(self.fix_ids(), [])


class TestLockfilePinningNotes(PatcherTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("setup.py", "")
        self.write("pytest.ini", "[pytest]\n")
        self.write(".gitignore", FULL_GITIGNORE)

    def test_annotates_unpinned_requirements_only(self) -> None:
        self.write(
            "requirements.txt",
            "# deps\n-r base.txt\nrequests==2.32.0\nflask>=3\nattrs  # comment == not a pin\n"
            "pkg===1.0 ; python_version < '3.13'\n",
        )
        (fix,) = build_autofix_patch(self.root)["fixes"]
        self.assertEqual((fix["id"], fix["path"], fix["created"]), ("lockfile-pinning-notes", "requirements.txt", False))
        apply_patch(self.root, fix["diff"])
        self.assertEqual(
            self.read("requirements.txt"),
            f"# deps\n-r base.txt\nrequests==2.32.0\n{PIN_NOTE}\nflask>=3\n{PIN_NOTE}\n"
            "attrs  # comment == not a pin\npkg===1.0 ; python_version < '3.13'\n",
        )

    def test_hash_continuation_lines_are_not_annotated(self) -> None:
        self.write("requirements.txt", "black \\\n    --hash=sha256:abc\n")
        apply_patch(self.root, build_autofix_patch(self.root)["patch"])
        self.assertEqual(self.read("requirements.txt"), f"{PIN_NOTE}\nblack \\\n    --hash=sha256:abc\n")

    def test_all_requirements_files_in_sorted_order(self) -> None:
        self.write("requirements.txt", "a\n")
        self.write("requirements-dev.txt", "b\n")
        self.write("requirements.lock", "c\n")
        paths = [fix["path"] for fix in build_autofix_patch(self.root)["fixes"]]
        self.assertEqual(paths, ["requirements-dev.txt", "requirements.txt"])

    def test_pinned_and_annotated_files_need_no_fix(self) -> None:
        self.write("requirements.txt", f"a==1\n{PIN_NOTE}\nb\n")
        self.assertEqual(self.fix_ids(), [])

    def test_non_utf8_requirements_are_skipped(self) -> None:
        (self.root / "requirements-extra.txt").write_bytes(b"\xff\xfe\n")
        self.assertEqual(self.fix_ids(), [])


class TestWholePatch(PatcherTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("pyproject.toml", '[project]\nname = "x"\n')
        self.write("requirements.txt", "flask\n")
        (self.root / "tests").mkdir()

    def test_fix_order_and_patch_concatenation(self) -> None:
        result = build_autofix_patch(self.root)
        self.assertEqual(
            [fix["id"] for fix in result["fixes"]], ["pytest-config", "gitignore-cache", "lockfile-pinning-notes"]
        )
        self.assertEqual(result["patch"], "".join(fix["diff"] for fix in result["fixes"]))

    def test_deterministic_and_does_not_touch_disk(self) -> None:
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        first = build_autofix_patch(self.root)
        self.assertEqual(build_autofix_patch(str(self.root)), first)
        self.assertEqual({p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}, before)

    def test_applied_patch_is_idempotent(self) -> None:
        apply_patch(self.root, build_autofix_patch(self.root)["patch"])
        self.assertEqual(build_autofix_patch(self.root), {"fixes": [], "patch": ""})

    @unittest.skipUnless(shutil.which("git"), "git is not installed")
    def test_git_apply_accepts_patch(self) -> None:
        patch = build_autofix_patch(self.root)["patch"]
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "apply", "--check", "-"], cwd=self.root, input=patch.encode(), check=True)
