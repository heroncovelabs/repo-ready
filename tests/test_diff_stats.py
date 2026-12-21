import dataclasses
import textwrap
import unittest

from repo_ready.diff_stats import (
    HIGH_CHURN,
    HIGH_HUNKS,
    MEDIUM_CHURN,
    MEDIUM_HUNKS,
    DiffSummary,
    FileChurn,
    summarize_unified_diff,
)


def summarize(text: str) -> DiffSummary:
    return summarize_unified_diff(textwrap.dedent(text).lstrip("\n"))


def stats(summary: DiffSummary) -> list[tuple[str, int, int, int, bool]]:
    return [(f.path, f.additions, f.deletions, f.hunks, f.binary) for f in summary.files]


def hunk(added: int, deleted: int) -> str:
    return f"@@ -1,{deleted} +1,{added} @@\n" + "-x\n" * deleted + "+y\n" * added


class TestSummarizeUnifiedDiff(unittest.TestCase):
    def test_empty_and_whitespace_only_input(self) -> None:
        for text in ("", "\n", "\n\n  \n"):
            summary = summarize_unified_diff(text)
            self.assertEqual(summary, DiffSummary())
            self.assertEqual((summary.additions, summary.deletions, summary.hunks), (0, 0, 0))
            self.assertEqual(summary.binary_files, ())
            self.assertEqual(summary.risk, "low")

    def test_single_modified_file(self) -> None:
        summary = summarize(
            """
            diff --git a/src/app.py b/src/app.py
            index 1111111..2222222 100644
            --- a/src/app.py
            +++ b/src/app.py
            @@ -1,3 +1,4 @@
             keep
            -old
            +new
            +extra
             tail
            """
        )
        self.assertEqual(stats(summary), [("src/app.py", 2, 1, 1, False)])
        self.assertEqual(summary.files[0].changes, 3)
        self.assertEqual(summary.files[0].risk, "low")

    def test_multiple_files_sorted_with_totals(self) -> None:
        summary = summarize(
            """
            diff --git a/z.py b/z.py
            --- a/z.py
            +++ b/z.py
            @@ -1 +1 @@
            -a
            +b
            @@ -10,2 +10,1 @@
            -c
             d
            diff --git a/a.py b/a.py
            --- a/a.py
            +++ b/a.py
            @@ -1,0 +1,2 @@
            +e
            +f
            """
        )
        self.assertEqual(stats(summary), [("a.py", 2, 0, 1, False), ("z.py", 1, 2, 2, False)])
        self.assertEqual((summary.additions, summary.deletions, summary.hunks), (3, 2, 3))

    def test_header_lookalikes_inside_hunk_are_content(self) -> None:
        summary = summarize(
            """
            --- a/notes.md
            +++ b/notes.md
            @@ -1,2 +1,2 @@
            --- a/fake.md
            +++ b/fake.md
            -@@ -1 +1 @@
            +diff --git a/x b/x
            """
        )
        self.assertEqual(stats(summary), [("notes.md", 2, 2, 1, False)])

    def test_plain_diff_u_with_timestamps_and_no_newline_marker(self) -> None:
        summary = summarize(
            "--- old/a.txt\t2024-01-01 00:00:00\n"
            "+++ new/a.txt\t2024-01-02 00:00:00\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "\\ No newline at end of file\n"
            "+b\n"
            "\\ No newline at end of file\n"
            "--- other.txt\n"
            "+++ other.txt\n"
            "@@ -1,0 +1 @@\n"
            "+c\n"
        )
        self.assertEqual(stats(summary), [("new/a.txt", 1, 1, 1, False), ("other.txt", 1, 0, 1, False)])

    def test_new_and_deleted_files(self) -> None:
        summary = summarize(
            """
            diff --git a/new.py b/new.py
            new file mode 100644
            --- /dev/null
            +++ b/new.py
            @@ -0,0 +1,2 @@
            +a
            +b
            diff --git a/gone.py b/gone.py
            deleted file mode 100644
            --- a/gone.py
            +++ /dev/null
            @@ -1,3 +0,0 @@
            -a
            -b
            -c
            """
        )
        self.assertEqual(stats(summary), [("gone.py", 0, 3, 1, False), ("new.py", 2, 0, 1, False)])

    def test_rename_mode_change_and_quoted_paths(self) -> None:
        summary = summarize(
            r"""
            diff --git a/old name.py b/new name.py
            similarity index 100%
            rename from old name.py
            rename to new name.py
            diff --git a/run.sh b/run.sh
            old mode 100644
            new mode 100755
            diff --git "a/caf\303\251.txt" "b/caf\303\251.txt"
            --- "a/caf\303\251.txt"
            +++ "b/caf\303\251.txt"
            @@ -1 +1 @@
            -a
            +b
            """
        )
        self.assertEqual(
            stats(summary),
            [
                ("café.txt", 1, 1, 1, False),
                ("new name.py", 0, 0, 0, False),
                ("run.sh", 0, 0, 0, False),
            ],
        )

    def test_binary_changes(self) -> None:
        summary = summarize(
            """
            diff --git a/logo.png b/logo.png
            index 1111111..2222222 100644
            Binary files a/logo.png and b/logo.png differ
            diff --git a/font.woff b/font.woff
            new file mode 100644
            GIT binary patch
            literal 4
            LcmZQzU|;|M00aO5

            literal 0
            HcmV?d00001

            Binary files old/data.bin and new/data.bin differ
            """
        )
        self.assertEqual(
            stats(summary),
            [
                ("font.woff", 0, 0, 0, True),
                ("logo.png", 0, 0, 0, True),
                ("new/data.bin", 0, 0, 0, True),
            ],
        )
        self.assertEqual(summary.binary_files, ("font.woff", "logo.png", "new/data.bin"))
        self.assertEqual({f.risk for f in summary.files}, {"medium"})

    def test_repeated_sections_for_same_path_are_merged(self) -> None:
        text = "--- a/f.py\n+++ b/f.py\n" + hunk(1, 0)
        summary = summarize_unified_diff(text + text)
        self.assertEqual(stats(summary), [("f.py", 2, 0, 2, False)])

    def test_crlf_and_form_feed_content(self) -> None:
        summary = summarize_unified_diff(
            "--- a/f.txt\r\n+++ b/f.txt\r\n@@ -1 +1,2 @@\r\n-a\fb\r\n+c\r\n+d\x0be\r\n"
        )
        self.assertEqual(stats(summary), [("f.txt", 2, 1, 1, False)])


class TestMalformedInput(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        for value in (None, b"--- a\n", 3, ["x"]):
            with self.assertRaises(TypeError):
                summarize_unified_diff(value)  # type: ignore[arg-type]

    def test_garbage_text_yields_empty_summary(self) -> None:
        self.assertEqual(summarize_unified_diff("hello\nworld\n+not a diff\n-nope\n"), DiffSummary())

    def test_truncated_and_overlong_hunks(self) -> None:
        summary = summarize(
            """
            --- a/short.py
            +++ b/short.py
            @@ -1,5 +1,5 @@
            -only one line
            --- a/long.py
            +++ b/long.py
            @@ -1 +1 @@
            -a
            +b
            +unexpected extra
            """
        )
        # The truncated hunk ends at the next header; extra lines are ignored.
        self.assertEqual(stats(summary), [("long.py", 1, 1, 1, False), ("short.py", 0, 1, 1, False)])

    def test_unsafe_or_missing_paths_are_omitted(self) -> None:
        summary = summarize(
            """
            --- a/../escape.py
            +++ b/../escape.py
            @@ -1 +1 @@
            -a
            +b
            --- /etc/passwd
            +++ /etc/passwd
            @@ -1 +1 @@
            -a
            +b
            @@ -1 +1 @@
            -orphan
            +hunk
            diff --git "a/unterminated
            diff --git nonsense
            +++
            """
        )
        self.assertEqual(summary.files, ())

    def test_combined_diff_hunk_is_not_counted(self) -> None:
        summary = summarize(
            """
            diff --cc merged.py
            --- a/merged.py
            +++ b/merged.py
            @@@ -1,1 -1,1 +1,1 @@@
            - a
             +b
            """
        )
        self.assertEqual(stats(summary), [("merged.py", 0, 0, 0, False)])

    def test_secret_content_is_not_retained(self) -> None:
        secret = "AKIA" + "ABCD" * 4
        summary = summarize_unified_diff(
            f"--- a/.env\n+++ b/.env\n@@ -1 +1 @@\n-KEY=hunter2\n+KEY={secret}\n"
        )
        self.assertEqual(stats(summary), [(".env", 1, 1, 1, False)])
        self.assertNotIn(secret, repr(summary))
        self.assertNotIn("hunter2", repr(summary))


class TestRiskTiers(unittest.TestCase):
    def test_churn_boundaries(self) -> None:
        self.assertEqual(FileChurn("f", additions=MEDIUM_CHURN - 1).risk, "low")
        self.assertEqual(FileChurn("f", additions=MEDIUM_CHURN).risk, "medium")
        self.assertEqual(FileChurn("f", additions=HIGH_CHURN - 1).risk, "medium")
        self.assertEqual(FileChurn("f", additions=HIGH_CHURN // 2, deletions=HIGH_CHURN // 2).risk, "high")

    def test_hunk_boundaries(self) -> None:
        self.assertEqual(FileChurn("f", hunks=MEDIUM_HUNKS - 1).risk, "low")
        self.assertEqual(FileChurn("f", hunks=MEDIUM_HUNKS).risk, "medium")
        self.assertEqual(FileChurn("f", hunks=HIGH_HUNKS - 1).risk, "medium")
        self.assertEqual(FileChurn("f", hunks=HIGH_HUNKS).risk, "high")

    def test_binary_is_at_least_medium(self) -> None:
        self.assertEqual(FileChurn("f", binary=True).risk, "medium")
        self.assertEqual(FileChurn("f", hunks=HIGH_HUNKS, binary=True).risk, "high")

    def test_summary_risk_is_highest_file_tier(self) -> None:
        text = "--- a/small.py\n+++ b/small.py\n" + hunk(1, 1)
        text += "--- a/big.py\n+++ b/big.py\n" + hunk(HIGH_CHURN, 0)
        summary = summarize_unified_diff(text)
        self.assertEqual([(f.path, f.risk) for f in summary.files], [("big.py", "high"), ("small.py", "low")])
        self.assertEqual(summary.risk, "high")


class TestModels(unittest.TestCase):
    def test_models_are_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            FileChurn("f").additions = 1  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            DiffSummary().files = ()  # type: ignore[misc]

    def test_invalid_counts_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FileChurn("f", additions=-1)
        with self.assertRaises(TypeError):
            FileChurn("f", hunks=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileChurn("f", deletions=True)


class TestDeterminism(unittest.TestCase):
    def test_repeated_runs_and_section_order_give_equal_results(self) -> None:
        first = "--- a/b.py\n+++ b/b.py\n" + hunk(2, 1)
        second = "diff --git a/a.bin b/a.bin\nBinary files a/a.bin and b/a.bin differ\n"
        forward = summarize_unified_diff(first + second)
        self.assertEqual(forward, summarize_unified_diff(first + second))
        self.assertEqual(forward, summarize_unified_diff(second + first))
        self.assertEqual(repr(forward), repr(summarize_unified_diff(second + first)))
        self.assertEqual([f.path for f in forward.files], ["a.bin", "b.py"])


if __name__ == "__main__":
    unittest.main()
