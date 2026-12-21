import unittest

from repo_ready.harness_eval_diff_minimality_scorer import (
    VERDICT_EMPTY,
    VERDICT_MINIMAL,
    VERDICT_OUT_OF_SCOPE,
    VERDICT_SPRAWLING,
    FileChurn,
    parse_patch_churn,
    score_file_churn,
    score_patch,
)

ALLOWED = ("src/pkg/scorer.py", "tests/test_scorer.py")

SINGLE_FILE_DIFF = """\
diff --git a/src/pkg/scorer.py b/src/pkg/scorer.py
index 1111111..2222222 100644
--- a/src/pkg/scorer.py
+++ b/src/pkg/scorer.py
@@ -1,3 +1,4 @@
 import os
+import sys

 VALUE = 1
"""

MULTI_FILE_DIFF = """\
diff --git a/src/pkg/scorer.py b/src/pkg/scorer.py
--- a/src/pkg/scorer.py
+++ b/src/pkg/scorer.py
@@ -1,2 +1,2 @@
-OLD = 1
+NEW = 1
 KEEP = 2
diff --git a/tests/test_scorer.py b/tests/test_scorer.py
new file mode 100644
--- /dev/null
+++ b/tests/test_scorer.py
@@ -0,0 +1,2 @@
+def test_ok():
+    assert True
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -1 +1 @@
-public repo notes
+private repo notes
"""


class ParsePatchChurnTests(unittest.TestCase):
    def test_single_file_counts(self) -> None:
        self.assertEqual(
            parse_patch_churn(SINGLE_FILE_DIFF),
            (FileChurn("src/pkg/scorer.py", added=1, removed=0),),
        )

    def test_multi_file_sorted_by_path(self) -> None:
        self.assertEqual(
            parse_patch_churn(MULTI_FILE_DIFF),
            (
                FileChurn("README.md", 1, 1),
                FileChurn("src/pkg/scorer.py", 1, 1),
                FileChurn("tests/test_scorer.py", 2, 0),
            ),
        )

    def test_deleted_file_uses_old_path(self) -> None:
        diff = (
            "diff --git a/old.txt b/old.txt\n"
            "deleted file mode 100644\n"
            "--- a/old.txt\n"
            "+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n"
            "-one\n"
            "-two\n"
        )
        self.assertEqual(parse_patch_churn(diff), (FileChurn("old.txt", 0, 2),))

    def test_plain_unified_diff_without_git_header(self) -> None:
        diff = "--- a/x.py\t2026-01-01\n+++ b/x.py\t2026-01-02\n@@ -1 +1,2 @@\n a\n+b\n"
        self.assertEqual(parse_patch_churn(diff), (FileChurn("x.py", 1, 0),))

    def test_rename_and_binary_count_as_touched_without_churn(self) -> None:
        diff = (
            "diff --git a/a.txt b/docs/a.txt\n"
            "similarity index 100%\n"
            "rename from a.txt\n"
            "rename to docs/a.txt\n"
            "diff --git a/logo.png b/logo.png\n"
            "Binary files a/logo.png and b/logo.png differ\n"
        )
        self.assertEqual(
            parse_patch_churn(diff),
            (FileChurn("docs/a.txt", 0, 0), FileChurn("logo.png", 0, 0)),
        )

    def test_no_newline_marker_is_ignored(self) -> None:
        diff = (
            "--- a/x.txt\n+++ b/x.txt\n@@ -1 +1 @@\n-a\n"
            "\\ No newline at end of file\n+b\n\\ No newline at end of file\n"
        )
        self.assertEqual(parse_patch_churn(diff), (FileChurn("x.txt", 1, 1),))

    def test_header_lookalikes_inside_hunk_are_content(self) -> None:
        diff = "--- a/x.txt\n+++ b/x.txt\n@@ -1 +1 @@\n--- removed\n+++ added\n"
        self.assertEqual(parse_patch_churn(diff), (FileChurn("x.txt", 1, 1),))

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_patch_churn(""), ())

    def test_deterministic(self) -> None:
        self.assertEqual(parse_patch_churn(MULTI_FILE_DIFF), parse_patch_churn(MULTI_FILE_DIFF))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_patch_churn(b"diff")  # type: ignore[arg-type]

    def test_rejects_hunk_without_file(self) -> None:
        with self.assertRaises(ValueError):
            parse_patch_churn("@@ -1 +1 @@\n-a\n+b\n")

    def test_rejects_malformed_hunk_header(self) -> None:
        with self.assertRaises(ValueError):
            parse_patch_churn("--- a/x\n+++ b/x\n@@ bogus @@\n")

    def test_rejects_truncated_hunk(self) -> None:
        with self.assertRaises(ValueError):
            parse_patch_churn("--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n a\n")

    def test_rejects_hunk_overrun(self) -> None:
        with self.assertRaises(ValueError):
            parse_patch_churn("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n-b\n+c\n")

    def test_rejects_unsafe_paths(self) -> None:
        for diff in (
            "--- a/../etc/passwd\n+++ b/../etc/passwd\n",
            "--- /etc/passwd\n+++ /etc/passwd\n",
            "diff --git a/../x b/../x\n",
        ):
            with self.subTest(diff=diff), self.assertRaises(ValueError):
                parse_patch_churn(diff)

    def test_rejects_malformed_diff_git_header(self) -> None:
        with self.assertRaises(ValueError):
            parse_patch_churn("diff --git onlyone\n")


class FileChurnTests(unittest.TestCase):
    def test_normalizes_path_and_reports_churn(self) -> None:
        item = FileChurn("src\\pkg\\a.py", 3, 2)
        self.assertEqual(item.path, "src/pkg/a.py")
        self.assertEqual(item.churn, 5)

    def test_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            FileChurn("", 1, 0)
        with self.assertRaises(ValueError):
            FileChurn("a.py", -1, 0)
        with self.assertRaises(TypeError):
            FileChurn("a.py", 1.5, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileChurn("a.py", True, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FileChurn("../a.py", 1, 0)


class ScoreTests(unittest.TestCase):
    def test_single_in_scope_addition_is_minimal(self) -> None:
        report = score_patch(SINGLE_FILE_DIFF, ALLOWED)
        self.assertEqual(report.verdict, VERDICT_MINIMAL)
        self.assertEqual(report.touched_files, 1)
        self.assertEqual(report.touched_directories, 1)
        self.assertEqual(report.locality, 1.0)
        self.assertEqual(report.spread, 0.0)
        self.assertEqual(report.churn_ratio, 0.0)
        self.assertEqual(report.score, 100.0)
        self.assertEqual(report.out_of_scope_paths, ())

    def test_out_of_scope_file_lowers_locality(self) -> None:
        report = score_patch(MULTI_FILE_DIFF, ALLOWED)
        self.assertEqual(report.verdict, VERDICT_OUT_OF_SCOPE)
        self.assertEqual(report.out_of_scope_paths, ("README.md",))
        self.assertEqual(report.added_lines, 4)
        self.assertEqual(report.removed_lines, 2)
        self.assertEqual(report.locality, 0.6667)
        self.assertEqual(report.touched_directories, 3)
        self.assertEqual(report.spread, 0.6667)
        self.assertEqual(report.churn_ratio, 0.6667)
        # 100 * (0.6 * 4/6 + 0.25 * 1/3 + 0.15 * 1/3)
        self.assertEqual(report.score, 53.33)

    def test_directory_allowance_with_trailing_slash(self) -> None:
        report = score_patch(MULTI_FILE_DIFF, ("src/", "tests/", "README.md"))
        self.assertEqual(report.out_of_scope_paths, ())
        self.assertEqual(report.locality, 1.0)

    def test_directory_allowance_does_not_match_prefix_sibling(self) -> None:
        files = [FileChurn("srcextra/a.py", 1, 0)]
        report = score_file_churn(files, ("src/",))
        self.assertEqual(report.out_of_scope_paths, ("srcextra/a.py",))

    def test_in_scope_but_sprawling(self) -> None:
        files = [FileChurn(f"d{index}/f.py", 5, 5) for index in range(4)]
        report = score_file_churn(files, [item.path for item in files])
        # spread 3/4, churn ratio 1.0 -> 100 * (0.6 + 0.25 * 0.25 + 0)
        self.assertEqual(report.score, 66.25)
        self.assertEqual(report.verdict, VERDICT_SPRAWLING)

    def test_zero_churn_locality_uses_file_share(self) -> None:
        files = [FileChurn("a.txt"), FileChurn("b.txt")]
        report = score_file_churn(files, ("a.txt",))
        self.assertEqual(report.locality, 0.5)
        self.assertEqual(report.churn_ratio, 0.0)

    def test_duplicate_entries_are_merged(self) -> None:
        report = score_file_churn(
            [FileChurn("a.py", 1, 0), FileChurn("./a.py", 2, 3)], ("a.py",)
        )
        self.assertEqual(report.files, (FileChurn("a.py", 3, 3),))
        self.assertEqual(report.churn_ratio, 1.0)

    def test_order_independent(self) -> None:
        files = [FileChurn("b/x.py", 1, 0), FileChurn("a/y.py", 0, 2)]
        forward = score_file_churn(files, ("a/", "b/"))
        backward = score_file_churn(list(reversed(files)), ("b/", "a/"))
        self.assertEqual(forward, backward)

    def test_empty_patch(self) -> None:
        report = score_patch("", ALLOWED)
        self.assertEqual(report.verdict, VERDICT_EMPTY)
        self.assertEqual(report.score, 0.0)
        self.assertEqual(report.touched_files, 0)

    def test_to_dict(self) -> None:
        data = score_patch(SINGLE_FILE_DIFF, ALLOWED).to_dict()
        self.assertEqual(
            data["files"], [{"path": "src/pkg/scorer.py", "added": 1, "removed": 0}]
        )
        self.assertEqual(data["verdict"], VERDICT_MINIMAL)
        self.assertEqual(data["score"], 100.0)

    def test_rejects_invalid_allowed_paths(self) -> None:
        with self.assertRaises(TypeError):
            score_patch(SINGLE_FILE_DIFF, "src/pkg/scorer.py")
        with self.assertRaises(ValueError):
            score_patch(SINGLE_FILE_DIFF, ("",))
        with self.assertRaises(ValueError):
            score_patch(SINGLE_FILE_DIFF, (None,))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            score_patch(SINGLE_FILE_DIFF, ("/abs/path.py",))

    def test_rejects_non_file_churn_entries(self) -> None:
        with self.assertRaises(TypeError):
            score_file_churn([("a.py", 1, 0)], ("a.py",))  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
