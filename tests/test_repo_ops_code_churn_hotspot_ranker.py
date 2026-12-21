import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.repo_ops_code_churn_hotspot_ranker import (
    ChurnHotspot,
    rankChurnHotspots,
)

NOW = datetime(2024, 3, 1, 12, 0, 0, tzinfo=timezone.utc)

PUBLIC_REPO_LOG = """\
commit 1111111111111111111111111111111111111111
Author: The Ormas team <team@example.invalid>
Date:   Thu Feb 29 10:00:00 2024 +0000

    Tighten Graded checks for the public repo

10\t2\tsrc/app.py
3\t1\tsrc/util.py

commit 2222222222222222222222222222222222222222
Merge: 1111111 3333333
Author: The Ormas team <team@example.invalid>
Date:   Wed Feb 28 09:30:00 2024 +0000

    Sync private repo fixes

5\t5\tsrc/app.py
-\t-\tassets/logo.png

commit 3333333333333333333333333333333333333333
Author: The Ormas team <team@example.invalid>
Date:   Mon Jan 1 08:00:00 2024 +0000

    Initial import

100\t0\tsrc/util.py
40\t0\tREADME.md
"""


class TestRanking(unittest.TestCase):
    def test_ranks_by_commits_then_churn_then_path(self) -> None:
        result = rankChurnHotspots(PUBLIC_REPO_LOG)
        self.assertEqual(
            [(h.rank, h.path, h.commits, h.churn) for h in result],
            [
                (1, "src/util.py", 2, 104),
                (2, "src/app.py", 2, 22),
                (3, "README.md", 1, 40),
                (4, "assets/logo.png", 1, 0),
            ],
        )

    def test_line_counts_and_to_dict(self) -> None:
        app = rankChurnHotspots(PUBLIC_REPO_LOG)[1]
        self.assertEqual(
            app,
            ChurnHotspot(rank=2, path="src/app.py", commits=2, lines_added=15, lines_deleted=7),
        )
        self.assertEqual(
            app.to_dict(),
            {
                "rank": 2,
                "path": "src/app.py",
                "commits": 2,
                "lines_added": 15,
                "lines_deleted": 7,
                "churn": 22,
            },
        )

    def test_path_tie_breaks_alphabetically(self) -> None:
        log = "commit abc\n\n1\t1\tz.py\n1\t1\ta.py\n"
        self.assertEqual([h.path for h in rankChurnHotspots(log)], ["a.py", "z.py"])

    def test_deterministic_across_calls(self) -> None:
        self.assertEqual(rankChurnHotspots(PUBLIC_REPO_LOG), rankChurnHotspots(PUBLIC_REPO_LOG))

    def test_empty_log_yields_nothing(self) -> None:
        self.assertEqual(rankChurnHotspots(""), [])
        self.assertEqual(rankChurnHotspots("\n\n"), [])

    def test_commit_without_changes_is_ignored(self) -> None:
        log = "commit abc\nDate: 2024-02-01T00:00:00+00:00\n\n    empty\n"
        self.assertEqual(rankChurnHotspots(log), [])

    def test_duplicate_path_in_one_commit_counts_once(self) -> None:
        log = "commit abc\n\n1\t2\tsrc/a.py\n3\t4\tsrc/a.py\n"
        (hotspot,) = rankChurnHotspots(log)
        self.assertEqual((hotspot.commits, hotspot.lines_added, hotspot.lines_deleted), (1, 4, 6))

    def test_limit(self) -> None:
        self.assertEqual(
            [h.path for h in rankChurnHotspots(PUBLIC_REPO_LOG, limit=2)],
            ["src/util.py", "src/app.py"],
        )
        self.assertEqual(rankChurnHotspots(PUBLIC_REPO_LOG, limit=0), [])

    def test_crlf_line_endings(self) -> None:
        log = PUBLIC_REPO_LOG.replace("\n", "\r\n")
        self.assertEqual(rankChurnHotspots(log), rankChurnHotspots(PUBLIC_REPO_LOG))


class TestRenames(unittest.TestCase):
    def test_plain_rename_credits_new_path(self) -> None:
        log = "commit abc\n\n2\t1\told.py => new.py\n"
        self.assertEqual(rankChurnHotspots(log)[0].path, "new.py")

    def test_brace_rename_credits_new_path(self) -> None:
        log = (
            "commit abc\n\n"
            "1\t0\tsrc/{old => new}/mod.py\n"
            "1\t0\tsrc/{ => pkg}/init.py\n"
            "1\t0\tsrc/{legacy => }/main.py\n"
        )
        self.assertEqual(
            sorted(h.path for h in rankChurnHotspots(log)),
            ["src/main.py", "src/new/mod.py", "src/pkg/init.py"],
        )

    def test_rename_merges_with_existing_history(self) -> None:
        log = "commit aaa\n\n1\t1\tsrc/b.py\n\ncommit bbb\n\n2\t2\tsrc/a.py => src/b.py\n"
        (hotspot,) = rankChurnHotspots(log)
        self.assertEqual((hotspot.path, hotspot.commits, hotspot.churn), ("src/b.py", 2, 6))


class TestRecencyWindow(unittest.TestCase):
    def test_window_excludes_old_commits(self) -> None:
        result = rankChurnHotspots(PUBLIC_REPO_LOG, now=NOW, window_days=30)
        self.assertEqual(
            [(h.path, h.commits, h.churn) for h in result],
            [("src/app.py", 2, 22), ("src/util.py", 1, 4), ("assets/logo.png", 1, 0)],
        )

    def test_window_boundary_is_inclusive(self) -> None:
        log = "commit abc\nDate: 2024-02-01T12:00:00+00:00\n\n1\t0\ta.py\n"
        self.assertEqual(len(rankChurnHotspots(log, now=NOW, window_days=29)), 1)
        self.assertEqual(rankChurnHotspots(log, now=NOW, window_days=28), [])

    def test_iso_dates_with_offsets(self) -> None:
        log = "commit abc\nDate: 2024-02-29T23:00:00-05:00\n\n1\t0\ta.py\n"
        self.assertEqual(len(rankChurnHotspots(log, now=NOW, window_days=1)), 1)

    def test_now_with_other_timezone(self) -> None:
        now = NOW.astimezone(timezone(timedelta(hours=9)))
        self.assertEqual(
            rankChurnHotspots(PUBLIC_REPO_LOG, now=now, window_days=30),
            rankChurnHotspots(PUBLIC_REPO_LOG, now=NOW, window_days=30),
        )

    def test_dates_ignored_without_window(self) -> None:
        self.assertEqual(rankChurnHotspots(PUBLIC_REPO_LOG, now=NOW), rankChurnHotspots(PUBLIC_REPO_LOG))


class TestInvalidInput(unittest.TestCase):
    def test_log_text_must_be_str(self) -> None:
        for bad in (None, b"commit abc", ["commit abc"]):
            with self.assertRaises(TypeError):
                rankChurnHotspots(bad)  # type: ignore[arg-type]

    def test_now_must_be_datetime(self) -> None:
        with self.assertRaises(TypeError):
            rankChurnHotspots("", now="2024-03-01")  # type: ignore[arg-type]

    def test_now_must_be_aware(self) -> None:
        with self.assertRaises(ValueError):
            rankChurnHotspots("", now=datetime(2024, 3, 1), window_days=1)

    def test_window_requires_now(self) -> None:
        with self.assertRaises(ValueError):
            rankChurnHotspots("", window_days=7)

    def test_window_days_validation(self) -> None:
        for bad in (0, -3):
            with self.assertRaises(ValueError):
                rankChurnHotspots("", now=NOW, window_days=bad)
        for wrong in (True, 1.5, "7"):
            with self.assertRaises(TypeError):
                rankChurnHotspots("", now=NOW, window_days=wrong)  # type: ignore[arg-type]

    def test_limit_validation(self) -> None:
        with self.assertRaises(ValueError):
            rankChurnHotspots("", limit=-1)
        for wrong in (False, 2.0, "3"):
            with self.assertRaises(TypeError):
                rankChurnHotspots("", limit=wrong)  # type: ignore[arg-type]

    def test_window_requires_dated_commits(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: commit has no Date header"):
            rankChurnHotspots("commit abc\n\n1\t1\ta.py\n", now=NOW, window_days=7)

    def test_malformed_commit_line(self) -> None:
        for line in ("commit", "commit xyz", "commitabc"):
            with self.assertRaisesRegex(ValueError, "malformed commit line"):
                rankChurnHotspots(line + "\n")

    def test_unparseable_date(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: unparseable"):
            rankChurnHotspots("commit abc\nDate: yesterday\n")

    def test_date_without_offset(self) -> None:
        with self.assertRaisesRegex(ValueError, "offset-less"):
            rankChurnHotspots("commit abc\nDate: 2024-02-01T00:00:00\n")

    def test_entry_before_commit(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: entry appears before any commit"):
            rankChurnHotspots("1\t1\ta.py\ncommit abc\n")

    def test_unrecognized_lines(self) -> None:
        for line in ("1 1 a.py", "x\t1\ta.py", "1\t-1\ta.py", "1\t1", "random text"):
            with self.assertRaisesRegex(ValueError, "line 2: unrecognized log line"):
                rankChurnHotspots("commit abc\n" + line + "\n")

    def test_empty_rename_target(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty path"):
            rankChurnHotspots("commit abc\n1\t1\told.py => \n")


if __name__ == "__main__":
    unittest.main()
