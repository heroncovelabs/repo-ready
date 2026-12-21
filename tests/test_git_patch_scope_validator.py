import unittest

from repo_ready.git_patch_scope_validator import (
    ADDED,
    COPIED,
    DELETED,
    IMMUTABLE,
    MODIFIED,
    OUTSIDE_ALLOWED,
    RENAMED,
    FileChange,
    PatchScopeError,
    ScopeViolation,
    check_paths_scope,
    normalize_repo_path,
    parse_git_diff_headers,
    validate_patch_scope,
)

MODIFY = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,2 +1,2 @@
 import os
-x = 1
+x = 2
"""

ADD = """\
diff --git a/tests/test_new.py b/tests/test_new.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/tests/test_new.py
@@ -0,0 +1 @@
+def test_ok(): pass
"""

DELETE = """\
diff --git a/old/legacy.py b/old/legacy.py
deleted file mode 100644
index 4444444..0000000
--- a/old/legacy.py
+++ /dev/null
@@ -1 +0,0 @@
-print("bye")
"""

RENAME = """\
diff --git a/src/before.py b/src/after.py
similarity index 100%
rename from src/before.py
rename to src/after.py
"""

COPY = """\
diff --git a/pyproject.toml b/src/copied.toml
similarity index 100%
copy from pyproject.toml
copy to src/copied.toml
"""

SCOPE = ["src/app.py", "tests/test_new.py"]
IMMUTABLE_SCOPE = ["pyproject.toml", "tests/test_smoke.py"]


class TestNormalizeRepoPath(unittest.TestCase):
    def test_plain_and_trailing_slash(self) -> None:
        self.assertEqual(normalize_repo_path("src/app.py"), "src/app.py")
        self.assertEqual(normalize_repo_path("src/pkg/"), "src/pkg")

    def test_rejects_unsafe_paths(self) -> None:
        for bad in (
            "",
            "/",
            "/etc/passwd",
            "C:/repo/file.py",
            "../outside.py",
            "src/../../x",
            "./src/app.py",
            "src//app.py",
            "src\\app.py",
            "src/\x00.py",
        ):
            with self.subTest(path=bad), self.assertRaises(PatchScopeError):
                normalize_repo_path(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(PatchScopeError):
            normalize_repo_path(None)  # type: ignore[arg-type]


class TestParseGitDiffHeaders(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_git_diff_headers(""), ())

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_git_diff_headers(b"diff")  # type: ignore[arg-type]

    def test_modify(self) -> None:
        self.assertEqual(
            parse_git_diff_headers(MODIFY),
            (FileChange("src/app.py", "src/app.py", MODIFIED),),
        )

    def test_add_and_delete(self) -> None:
        self.assertEqual(
            parse_git_diff_headers(ADD + DELETE),
            (
                FileChange("old/legacy.py", None, DELETED),
                FileChange(None, "tests/test_new.py", ADDED),
            ),
        )

    def test_rename_and_copy(self) -> None:
        changes = parse_git_diff_headers(RENAME + COPY)
        self.assertEqual(
            changes,
            (
                FileChange("src/before.py", "src/after.py", RENAMED),
                FileChange("pyproject.toml", "src/copied.toml", COPIED),
            ),
        )
        self.assertEqual(changes[0].touched_paths, ("src/after.py", "src/before.py"))
        self.assertEqual(changes[1].touched_paths, ("src/copied.toml",))

    def test_output_is_sorted_and_order_independent(self) -> None:
        self.assertEqual(
            parse_git_diff_headers(MODIFY + ADD + DELETE),
            parse_git_diff_headers(DELETE + ADD + MODIFY),
        )

    def test_hunk_content_is_not_mistaken_for_headers(self) -> None:
        patch = (
            "diff --git a/src/app.py b/src/app.py\n"
            "--- a/src/app.py\n"
            "+++ b/src/app.py\n"
            "@@ -1,2 +1,2 @@\n"
            "--- a/pyproject.toml\n"
            "+++ b/pyproject.toml\n"
            " context\n"
        )
        self.assertEqual(
            parse_git_diff_headers(patch),
            (FileChange("src/app.py", "src/app.py", MODIFIED),),
        )

    def test_no_newline_marker(self) -> None:
        patch = MODIFY + "\\ No newline at end of file\n" + ADD
        self.assertEqual(len(parse_git_diff_headers(patch)), 2)

    def test_quoted_paths(self) -> None:
        patch = (
            'diff --git "a/docs/caf\\303\\251 notes.md" "b/docs/caf\\303\\251 notes.md"\n'
            'index 1111111..2222222 100644\n'
            'Binary files "a/docs/caf\\303\\251 notes.md" and '
            '"b/docs/caf\\303\\251 notes.md" differ\n'
        )
        self.assertEqual(
            parse_git_diff_headers(patch),
            (FileChange("docs/café notes.md", "docs/café notes.md", MODIFIED),),
        )

    def test_unquoted_paths_with_spaces(self) -> None:
        patch = "diff --git a/my dir/f.txt b/my dir/f.txt\nold mode 100644\nnew mode 100755\n"
        self.assertEqual(
            parse_git_diff_headers(patch),
            (FileChange("my dir/f.txt", "my dir/f.txt", MODIFIED),),
        )

    def test_ambiguous_header_resolved_by_file_headers(self) -> None:
        patch = (
            "diff --git a/x b/y b/z\n"
            "--- a/x b/y\n"
            "+++ b/z\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        self.assertEqual(
            parse_git_diff_headers(patch),
            (FileChange("x b/y", "z", RENAMED),),
        )

    def test_plain_unified_diff_with_timestamps(self) -> None:
        patch = (
            "--- a/src/app.py\t2026-01-01 00:00:00\n"
            "+++ b/src/app.py\t2026-01-02 00:00:00\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
            "--- a/README.md\n"
            "+++ b/README.md\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        self.assertEqual(
            parse_git_diff_headers(patch),
            (
                FileChange("README.md", "README.md", MODIFIED),
                FileChange("src/app.py", "src/app.py", MODIFIED),
            ),
        )

    def test_invalid_inputs_raise(self) -> None:
        cases = {
            "bare diff --git": "diff --git \n",
            "unparseable header only": "diff --git a/x b/y b/z\n",
            "unterminated quote": 'diff --git "a/x b/x\n',
            "invalid escape": 'diff --git "a/\\q" "b/\\q"\n',
            "invalid utf-8": 'diff --git "a/\\377" "b/\\377"\n',
            "hunk without section": "@@ -1 +1 @@\n-a\n+b\n",
            "combined diff": "diff --git a/x b/x\n@@@ -1 -1 +1 @@@\n",
            "truncated hunk": MODIFY.rsplit("\n", 2)[0] + "\n",
            "bad hunk line": MODIFY.replace("+x = 2", "?x = 2"),
            "plus without minus": "+++ b/x\n",
            "both dev null": "--- /dev/null\n+++ /dev/null\n",
            "absolute path": "--- /etc/passwd\n+++ /etc/passwd\n",
            "escaping path": "diff --git a/../x b/../x\n",
            "escaping rename": RENAME.replace("rename to src/after.py", "rename to ../x"),
        }
        for name, patch in cases.items():
            with self.subTest(case=name), self.assertRaises(PatchScopeError):
                parse_git_diff_headers(patch)


class TestCheckPathsScope(unittest.TestCase):
    def test_exact_and_directory_entries(self) -> None:
        self.assertEqual(
            check_paths_scope(["src/pkg/a.py", "README.md"], ["src/pkg/", "README.md"]),
            (),
        )

    def test_sibling_prefix_is_not_inside(self) -> None:
        self.assertEqual(
            check_paths_scope(["src/pkg_extra.py"], ["src/pkg"]),
            (ScopeViolation("src/pkg_extra.py", OUTSIDE_ALLOWED),),
        )

    def test_immutable_wins_over_allowed(self) -> None:
        self.assertEqual(
            check_paths_scope(["tests/test_smoke.py"], ["tests"], IMMUTABLE_SCOPE),
            (ScopeViolation("tests/test_smoke.py", IMMUTABLE),),
        )

    def test_both_reasons_reported(self) -> None:
        self.assertEqual(
            check_paths_scope(["pyproject.toml"], ["src"], IMMUTABLE_SCOPE),
            (
                ScopeViolation("pyproject.toml", IMMUTABLE),
                ScopeViolation("pyproject.toml", OUTSIDE_ALLOWED),
            ),
        )

    def test_empty_allowed_rejects_everything(self) -> None:
        self.assertEqual(
            check_paths_scope(["a.py"], []),
            (ScopeViolation("a.py", OUTSIDE_ALLOWED),),
        )

    def test_invalid_scope_entries(self) -> None:
        for allowed in ("src/app.py", 42, ["."], ["/abs"], ["../up"], [None]):
            with self.subTest(allowed=allowed), self.assertRaises(PatchScopeError):
                check_paths_scope(["src/app.py"], allowed)  # type: ignore[arg-type]
        with self.assertRaises(PatchScopeError):
            check_paths_scope(["src/app.py"], ["src"], "pyproject.toml")


class TestValidatePatchScope(unittest.TestCase):
    def test_in_scope_patch_passes(self) -> None:
        report = validate_patch_scope(MODIFY + ADD, SCOPE, IMMUTABLE_SCOPE)
        self.assertTrue(report.ok)
        self.assertEqual(report.touched_paths, ("src/app.py", "tests/test_new.py"))
        self.assertEqual(
            report.render(),
            "Graded patch scope check: PASS (2 path(s) touched, 0 violation(s))",
        )

    def test_rename_source_must_be_in_scope(self) -> None:
        report = validate_patch_scope(RENAME, ["src/after.py"])
        self.assertEqual(
            report.violations,
            (ScopeViolation("src/before.py", OUTSIDE_ALLOWED),),
        )

    def test_copy_from_immutable_is_allowed(self) -> None:
        report = validate_patch_scope(COPY, ["src"], IMMUTABLE_SCOPE)
        self.assertTrue(report.ok)
        self.assertEqual(report.touched_paths, ("src/copied.toml",))

    def test_delete_outside_scope_fails_with_rendered_report(self) -> None:
        patch = MODIFY + DELETE + MODIFY.replace("src/app.py", "pyproject.toml")
        report = validate_patch_scope(patch, SCOPE, IMMUTABLE_SCOPE)
        self.assertFalse(report.ok)
        self.assertEqual(
            report.render(),
            "Graded patch scope check: FAIL (3 path(s) touched, 3 violation(s))\n"
            "  old/legacy.py: outside allowed_paths\n"
            "  pyproject.toml: touches an immutable path\n"
            "  pyproject.toml: outside allowed_paths",
        )

    def test_deterministic(self) -> None:
        patch = DELETE + RENAME + MODIFY + COPY + ADD
        first = validate_patch_scope(patch, SCOPE, IMMUTABLE_SCOPE)
        second = validate_patch_scope(patch, reversed(SCOPE), IMMUTABLE_SCOPE[::-1])
        self.assertEqual(first, second)

    def test_empty_patch_passes(self) -> None:
        report = validate_patch_scope("", SCOPE)
        self.assertTrue(report.ok)
        self.assertEqual(report.changes, ())


if __name__ == "__main__":
    unittest.main()
