import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_diff_summary_135 import (
    DiffSummary,
    ExtensionSummary,
    FileDiffSummary,
    diff_summary,
    extension_of,
)

SIMPLE = (
    "diff --git a/src/app.py b/src/app.py\n"
    "index 1111111..2222222 100644\n"
    "--- a/src/app.py\n"
    "+++ b/src/app.py\n"
    "@@ -1,3 +1,4 @@\n"
    " import os\n"
    "-x = 1\n"
    "+x = 2\n"
    "+y = 3\n"
    " print(x)\n"
)


def by_path(summary: DiffSummary) -> dict[str, tuple[int, int]]:
    return {f.path: (f.added, f.removed) for f in summary.files}


class TestHappyPath(unittest.TestCase):
    def test_single_file_counts(self) -> None:
        result = diff_summary(SIMPLE)
        self.assertEqual(
            result.files,
            (FileDiffSummary("src/app.py", ".py", 2, 1),),
        )
        self.assertEqual(result.added, 2)
        self.assertEqual(result.removed, 1)

    def test_extension_totals(self) -> None:
        text = SIMPLE + (
            "diff --git a/README.md b/README.md\n"
            "--- a/README.md\n"
            "+++ b/README.md\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "+new\n"
        )
        result = diff_summary(text)
        self.assertEqual(
            result.extensions,
            (
                ExtensionSummary(".md", 1, 1, 1),
                ExtensionSummary(".py", 1, 2, 1),
            ),
        )
        self.assertEqual((result.added, result.removed), (3, 2))

    def test_paths_are_sorted(self) -> None:
        text = (
            "diff --git a/z.txt b/z.txt\n--- a/z.txt\n+++ b/z.txt\n"
            "@@ -0,0 +1 @@\n+z\n"
            "diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n"
            "@@ -0,0 +1 @@\n+a\n"
        )
        result = diff_summary(text)
        self.assertEqual([f.path for f in result.files], ["a.txt", "z.txt"])

    def test_same_path_in_two_sections_is_aggregated(self) -> None:
        text = SIMPLE + SIMPLE
        self.assertEqual(by_path(diff_summary(text)), {"src/app.py": (4, 2)})

    def test_added_file_uses_dev_null_old_side(self) -> None:
        text = (
            "diff --git a/new.go b/new.go\nnew file mode 100644\n"
            "--- /dev/null\n+++ b/new.go\n"
            "@@ -0,0 +1,2 @@\n+a\n+b\n"
        )
        self.assertEqual(by_path(diff_summary(text)), {"new.go": (2, 0)})

    def test_deleted_file_uses_old_path(self) -> None:
        text = (
            "diff --git a/old.rs b/old.rs\ndeleted file mode 100644\n"
            "--- a/old.rs\n+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n-a\n-b\n"
        )
        self.assertEqual(by_path(diff_summary(text)), {"old.rs": (0, 2)})

    def test_rename_without_hunks_is_listed_with_zero_counts(self) -> None:
        text = (
            "diff --git a/old.txt b/new.txt\nsimilarity index 100%\n"
            "rename from old.txt\nrename to new.txt\n"
        )
        self.assertEqual(by_path(diff_summary(text)), {"new.txt": (0, 0)})

    def test_binary_file_listed_with_zero_counts(self) -> None:
        text = (
            "diff --git a/img.png b/img.png\n"
            "Binary files a/img.png and b/img.png differ\n"
        )
        result = diff_summary(text)
        self.assertEqual(result.files, (FileDiffSummary("img.png", ".png", 0, 0),))

    def test_content_lines_looking_like_headers_are_counted(self) -> None:
        text = (
            "diff --git a/x.diff b/x.diff\n--- a/x.diff\n+++ b/x.diff\n"
            "@@ -1,2 +1,2 @@\n"
            "--- not a header\n"
            "+++ not a header either\n"
        )
        self.assertEqual(by_path(diff_summary(text)), {"x.diff": (1, 1)})

    def test_no_newline_marker_is_not_counted(self) -> None:
        text = (
            "--- a/n.txt\n+++ b/n.txt\n"
            "@@ -1 +1 @@\n-a\n\\ No newline at end of file\n+a\n"
            "\\ No newline at end of file\n"
        )
        self.assertEqual(by_path(diff_summary(text)), {"n.txt": (1, 1)})

    def test_hunk_header_without_counts_defaults_to_one(self) -> None:
        text = "--- a/h\n+++ b/h\n@@ -3 +3 @@\n-a\n+b\n"
        self.assertEqual(by_path(diff_summary(text)), {"h": (1, 1)})

    def test_multiple_hunks(self) -> None:
        text = (
            "--- a/m.c\n+++ b/m.c\n"
            "@@ -1,2 +1,2 @@\n-a\n+A\n b\n"
            "@@ -10 +10,2 @@\n-j\n+J\n+K\n"
        )
        self.assertEqual(by_path(diff_summary(text)), {"m.c": (3, 2)})

    def test_crlf_line_endings(self) -> None:
        text = "--- a/w.txt\r\n+++ b/w.txt\r\n@@ -1 +1 @@\r\n-a\r\n+b\r\n"
        self.assertEqual(by_path(diff_summary(text)), {"w.txt": (1, 1)})

    def test_empty_context_line_inside_hunk(self) -> None:
        text = "--- a/e\n+++ b/e\n@@ -1,3 +1,3 @@\n a\n\n-b\n+c\n"
        self.assertEqual(by_path(diff_summary(text)), {"e": (1, 1)})

    def test_tab_timestamp_suffix_is_stripped(self) -> None:
        text = "--- a/t c.txt\t2020-01-01\n+++ b/t c.txt\t2020-01-02\n@@ -0,0 +1 @@\n+x\n"
        self.assertEqual(by_path(diff_summary(text)), {"t c.txt": (1, 0)})

    def test_path_with_space_in_diff_git_header(self) -> None:
        text = "diff --git a/my dir/f.txt b/my dir/f.txt\n--- a/my dir/f.txt\n+++ b/my dir/f.txt\n@@ -0,0 +1 @@\n+x\n"
        self.assertEqual(by_path(diff_summary(text)), {"my dir/f.txt": (1, 0)})

    def test_result_is_frozen(self) -> None:
        result = diff_summary(SIMPLE)
        with self.assertRaises(FrozenInstanceError):
            result.added = 99  # type: ignore[misc]


class TestEmptyAndBoundary(unittest.TestCase):
    def test_empty_string_gives_empty_summary(self) -> None:
        result = diff_summary("")
        self.assertEqual(result, DiffSummary())
        self.assertEqual((result.added, result.removed), (0, 0))

    def test_only_blank_lines(self) -> None:
        result = diff_summary("\n\n\n")
        self.assertEqual(result.files, ())

    def test_hunk_line_after_complete_hunk_rejected(self) -> None:
        with self.assertRaises(ValueError):
            diff_summary("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n+c\n")

    def test_header_only_file_section(self) -> None:
        result = diff_summary("--- a/only.txt\n+++ b/only.txt\n")
        self.assertEqual(by_path(result), {"only.txt": (0, 0)})

    def test_zero_length_hunk_counts(self) -> None:
        text = "--- a/z\n+++ b/z\n@@ -0,0 +0,0 @@\n"
        self.assertEqual(by_path(diff_summary(text)), {"z": (0, 0)})

    def test_large_counts(self) -> None:
        big = 10**18
        text = f"--- a/big\n+++ b/big\n@@ -1,{big} +1,{big} @@\n" + "-x\n"
        with self.assertRaises(ValueError):
            diff_summary(text)  # declared counts not satisfied: truncated hunk
        text = f"--- /dev/null\n+++ b/big\n@@ -0,0 +1,{big} @@\n" + ""
        with self.assertRaises(ValueError):
            diff_summary(text)

    def test_dotfile_and_no_extension(self) -> None:
        self.assertEqual(extension_of(".gitignore"), "")
        self.assertEqual(extension_of("Makefile"), "")
        self.assertEqual(extension_of("dir.d/Makefile"), "")
        self.assertEqual(extension_of("a/b.tar.gz"), ".gz")
        self.assertEqual(extension_of("a/.env.local"), ".local")

    def test_files_without_extension_group_under_empty_extension(self) -> None:
        text = "--- a/Makefile\n+++ b/Makefile\n@@ -1 +1 @@\n-a\n+b\n"
        result = diff_summary(text)
        self.assertEqual(result.extensions, (ExtensionSummary("", 1, 1, 1),))


class TestMalformedInput(unittest.TestCase):
    def assertInvalid(self, text: str) -> None:
        with self.assertRaises(ValueError):
            diff_summary(text)

    def test_hunk_without_file_header(self) -> None:
        self.assertInvalid("@@ -1 +1 @@\n-a\n+b\n")

    def test_malformed_hunk_header(self) -> None:
        self.assertInvalid("--- a/x\n+++ b/x\n@@ nonsense @@\n")

    def test_hunk_with_too_many_lines(self) -> None:
        self.assertInvalid("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n+c\n")

    def test_hunk_with_too_few_lines_at_eof(self) -> None:
        self.assertInvalid("--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n-a\n+b\n")

    def test_unexpected_line_inside_hunk(self) -> None:
        self.assertInvalid("--- a/x\n+++ b/x\n@@ -1 +1 @@\nbogus\n")

    def test_quoted_path_rejected(self) -> None:
        self.assertInvalid('diff --git "a/x\\ty" "b/x\\ty"\n')
        self.assertInvalid('--- "a/x"\n+++ "b/x"\n')

    def test_unsafe_paths_rejected(self) -> None:
        self.assertInvalid("--- a//abs\n+++ b//abs\n")
        self.assertInvalid("--- a/../escape\n+++ b/../escape\n")
        self.assertInvalid("--- a/\n+++ b/\n")
        self.assertInvalid("diff --git a/x b/\n")

    def test_diff_git_without_b_side(self) -> None:
        self.assertInvalid("diff --git a/x\n")

    def test_both_sides_dev_null(self) -> None:
        self.assertInvalid("--- /dev/null\n+++ /dev/null\n@@ -0,0 +0,0 @@\n")

    def test_diff_git_path_mismatch_resolves_to_new_side(self) -> None:
        text = "diff --git a/x b/y\n--- a/x\n+++ b/y\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertEqual(by_path(diff_summary(text)), {"y": (1, 1)})


class TestInvalidArguments(unittest.TestCase):
    def test_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            diff_summary(b"--- a/x\n")  # type: ignore[arg-type]

    def test_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            diff_summary(None)  # type: ignore[arg-type]

    def test_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            diff_summary([SIMPLE])  # type: ignore[arg-type]

    def test_str_subclass_is_not_accepted_silently(self) -> None:
        class Sneaky(str):
            pass

        with self.assertRaises(TypeError):
            diff_summary(Sneaky(""))  # type: ignore[arg-type]

    def test_extension_of_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            extension_of(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            extension_of(["a.py"])  # type: ignore[arg-type]

    def test_file_summary_rejects_bad_types(self) -> None:
        with self.assertRaises(TypeError):
            FileDiffSummary(path=None, extension="", added=0, removed=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileDiffSummary(path="a", extension="", added=True, removed=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileDiffSummary(path="a", extension="", added=0, removed=1.0)  # type: ignore[arg-type]

    def test_file_summary_rejects_negative_and_empty(self) -> None:
        with self.assertRaises(ValueError):
            FileDiffSummary(path="a", extension="", added=-1, removed=0)
        with self.assertRaises(ValueError):
            FileDiffSummary(path="", extension="", added=0, removed=0)

    def test_extension_summary_rejects_bad_values(self) -> None:
        with self.assertRaises(TypeError):
            ExtensionSummary(extension=".py", files="1", added=0, removed=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ExtensionSummary(extension=".py", files=-1, added=0, removed=0)

    def test_diff_summary_rejects_bad_container_items(self) -> None:
        with self.assertRaises(TypeError):
            DiffSummary(files=[])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DiffSummary(files=({"path": "a"},))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DiffSummary(extensions=(None,))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DiffSummary(added=-1)


if __name__ == "__main__":
    unittest.main()
