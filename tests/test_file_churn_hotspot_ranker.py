import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from repo_ready.file_churn_hotspot_ranker import (
    DEFAULT_MAX_FILES,
    DEFAULT_MIN_CO_CHANGES,
    ChurnReport,
    CoChangePair,
    CoChangeReport,
    FileChurn,
    find_co_change_pairs,
    parse_numstat_log,
    rank_churn_hotspots,
    rank_file_churn_hotspots,
    render_churn_markdown,
    render_report_json,
    render_report_text,
    run_ranker_cli,
)

#: A small public repo history: ``src/app.py`` and ``src/util.py`` move
#: together while ``docs/readme.md`` stands alone.
SAMPLE_LOG = """\
commit:1111111111111111111111111111111111111111
10\t0\tsrc/app.py
2\t1\tsrc/util.py

commit:2222222222222222222222222222222222222222
3\t0\tsrc/app.py
1\t0\tsrc/util.py

commit:3333333333333333333333333333333333333333
5\t0\tdocs/readme.md
"""

#: A private repo history with a binary entry, a path that needs normalizing
#: and a merge commit that carried no numstat body.
MESSY_LOG = (
    "commit:aaaa\n"
    "-\t-\tassets/logo.png\n"
    "4\t2\t./src\\pkg\\mod.py\n"
    "\n"
    "commit:bbbb\n"
    "Merge branch 'main' into feature\n"
    "\n"
    "commit:cccc\n"
    "1\t0\tsrc/pkg/mod.py\n"
    "2\t2\tsrc/pkg/other.py\n"
)


class TestParseNumstatLog(unittest.TestCase):
    def test_parses_commit_header_and_numstat_rows(self) -> None:
        parsed = parse_numstat_log(SAMPLE_LOG)
        self.assertEqual(len(parsed), 3)
        self.assertEqual(
            parsed[0],
            {"src/app.py": (10, 0), "src/util.py": (2, 1)},
        )
        self.assertEqual(parsed[2], {"docs/readme.md": (5, 0)})

    def test_ignores_rows_before_first_header(self) -> None:
        parsed = parse_numstat_log("4\t1\tstray.py\ncommit:a\n1\t0\tkept.py\n")
        self.assertEqual(parsed, [{"kept.py": (1, 0)}])

    def test_empty_input_yields_no_commits(self) -> None:
        self.assertEqual(parse_numstat_log(""), [])
        self.assertEqual(parse_numstat_log([]), [])

    def test_blank_lines_and_merge_bodies_are_skipped(self) -> None:
        parsed = parse_numstat_log(MESSY_LOG)
        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[1], {})
        self.assertEqual(parsed[2], {"src/pkg/mod.py": (1, 0), "src/pkg/other.py": (2, 2)})

    def test_binary_counters_count_as_zero_lines(self) -> None:
        parsed = parse_numstat_log(MESSY_LOG)
        self.assertEqual(parsed[0]["assets/logo.png"], (0, 0))

    def test_paths_are_normalized(self) -> None:
        parsed = parse_numstat_log(MESSY_LOG)
        self.assertIn("src/pkg/mod.py", parsed[0])
        self.assertNotIn("src\\pkg\\mod.py", parsed[0])

    def test_duplicate_path_in_one_commit_counts_once(self) -> None:
        log = "commit:a\n3\t1\tsrc/x.py\n9\t9\t./src/x.py\n"
        self.assertEqual(parse_numstat_log(log), [{"src/x.py": (3, 1)}])

    def test_unsafe_paths_are_dropped(self) -> None:
        log = (
            "commit:a\n"
            "1\t0\t/etc/passwd\n"
            "1\t0\t../escape.py\n"
            "1\t0\tC:/drive.py\n"
            "1\t0\t/home/user/abs.py\n"
            "1\t0\t./ok.py\n"
        )
        self.assertEqual(parse_numstat_log(log), [{"ok.py": (1, 0)}])

    def test_malformed_counters_are_skipped(self) -> None:
        log = (
            "commit:a\n"
            "x\t0\tbad.py\n"
            "1\ty\tbad2.py\n"
            "only-one-column\n"
            "2\t3\tgood.py\n"
        )
        self.assertEqual(parse_numstat_log(log), [{"good.py": (2, 3)}])

    def test_space_separated_columns_are_accepted(self) -> None:
        parsed = parse_numstat_log("commit:a\n7 2 dir/with space/file.py\n")
        self.assertEqual(parsed, [{"dir/with space/file.py": (7, 2)}])

    def test_iterable_of_chunks_matches_a_single_string(self) -> None:
        chunks = ["commit:a\n1\t0\ta.py\n", "2\t0\tb.py\n\ncommit:b\n3\t0\ta.py\n"]
        self.assertEqual(parse_numstat_log(chunks), parse_numstat_log("".join(chunks)))

    def test_commits_without_numstat_still_keep_positions(self) -> None:
        parsed = parse_numstat_log("commit:a\ncommit:b\n1\t0\tx.py\ncommit:c\n")
        self.assertEqual(parsed, [{}, {"x.py": (1, 0)}, {}])

    def test_non_iterable_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_numstat_log(42)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_numstat_log(b"commit:a\n")

    def test_nested_relative_paths_collapse_dot_segments(self) -> None:
        parsed = parse_numstat_log("commit:a\n1\t0\t./src/./pkg//mod.py\n")
        self.assertEqual(parsed, [{"src/pkg/mod.py": (1, 0)}])

    def test_paths_that_escape_after_dot_segments_are_dropped(self) -> None:
        parsed = parse_numstat_log("commit:a\n1\t0\tsrc/../../etc/passwd\n")
        self.assertEqual(parsed, [{}])


class TestTerminology(unittest.TestCase):
    """The ranker speaks of a public repo, a private repo and Graded jobs."""

    def test_private_repo_history_records_the_same_shape_as_a_public_repo(self) -> None:
        report = rank_churn_hotspots(MESSY_LOG)
        self.assertEqual(report.commits, 3)
        self.assertEqual(report.files_touched, 3)
        self.assertEqual(report.total_churn, 11)

    def test_module_docstring_uses_graded_terminology(self) -> None:
        import repo_ready.file_churn_hotspot_ranker as ranker

        self.assertIn("public repo", ranker.__doc__ or "")
        self.assertIn("private repo", ranker.__doc__ or "")
        self.assertIn("Graded", ranker.__doc__ or "")


class TestRankChurnHotspots(unittest.TestCase):
    def test_ranks_by_churn_descending(self) -> None:
        report = rank_churn_hotspots(SAMPLE_LOG)
        self.assertIsInstance(report, ChurnReport)
        self.assertEqual(
            [entry.path for entry in report.entries],
            ["src/app.py", "docs/readme.md", "src/util.py"],
        )
        self.assertEqual(
            [(entry.churn, entry.added, entry.deleted, entry.commits) for entry in report.entries],
            [(13, 13, 0, 2), (5, 5, 0, 1), (4, 3, 1, 2)],
        )

    def test_report_totals(self) -> None:
        report = rank_churn_hotspots(SAMPLE_LOG)
        self.assertEqual(report.commits, 3)
        self.assertEqual(report.files_touched, 3)
        self.assertEqual(report.total_churn, 22)
        self.assertEqual(report.recent_window, 10)

    def test_ties_break_by_commits_then_path(self) -> None:
        log = (
            "commit:a\n5\t0\tzeta.py\n5\t0\talpha.py\n"
            "commit:b\n5\t0\talpha.py\n"
            "commit:c\n5\t0\tbeta.py\n"
        )
        report = rank_churn_hotspots(log)
        self.assertEqual(
            [(entry.path, entry.commits) for entry in report.entries],
            [("alpha.py", 2), ("beta.py", 1), ("zeta.py", 1)],
        )

    def test_result_is_independent_of_commit_order(self) -> None:
        reordered = (
            "commit:3333333333333333333333333333333333333333\n"
            "5\t0\tdocs/readme.md\n\n"
            "commit:2222222222222222222222222222222222222222\n"
            "3\t0\tsrc/app.py\n"
            "1\t0\tsrc/util.py\n\n"
            "commit:1111111111111111111111111111111111111111\n"
            "10\t0\tsrc/app.py\n"
            "2\t1\tsrc/util.py\n"
        )
        self.assertEqual(
            [(e.path, e.commits, e.churn) for e in rank_churn_hotspots(SAMPLE_LOG).entries],
            [(e.path, e.commits, e.churn) for e in rank_churn_hotspots(reordered).entries],
        )

    def test_recent_flag_uses_trailing_commit_window(self) -> None:
        report = rank_churn_hotspots(SAMPLE_LOG, recent_commits=1)
        recent = {entry.path: entry.recent for entry in report.entries}
        self.assertEqual(
            recent,
            {"src/app.py": False, "docs/readme.md": True, "src/util.py": False},
        )

    def test_zero_recent_commits_marks_nothing_recent(self) -> None:
        report = rank_churn_hotspots(SAMPLE_LOG, recent_commits=0)
        self.assertTrue(all(not entry.recent for entry in report.entries))

    def test_recent_window_larger_than_history_marks_everything(self) -> None:
        report = rank_churn_hotspots(SAMPLE_LOG, recent_commits=50)
        self.assertTrue(all(entry.recent for entry in report.entries))

    def test_max_files_caps_entries_but_keeps_counts(self) -> None:
        report = rank_churn_hotspots(SAMPLE_LOG, max_files=2)
        self.assertEqual([entry.path for entry in report.entries], ["src/app.py", "docs/readme.md"])
        self.assertEqual(report.files_touched, 3)
        self.assertEqual(report.total_churn, 18)

    def test_zero_max_files_returns_no_entries(self) -> None:
        report = rank_churn_hotspots(SAMPLE_LOG, max_files=0)
        self.assertEqual(report.entries, ())
        self.assertEqual(report.total_churn, 0)
        self.assertEqual(report.files_touched, 3)

    def test_empty_log_yields_empty_report(self) -> None:
        report = rank_churn_hotspots("")
        self.assertEqual(report.entries, ())
        self.assertEqual(report.commits, 0)
        self.assertEqual(report.files_touched, 0)
        self.assertEqual(report.total_churn, 0)

    def test_binary_files_contribute_commits_without_churn(self) -> None:
        report = rank_churn_hotspots(MESSY_LOG)
        entries = {entry.path: entry for entry in report.entries}
        logo = entries["assets/logo.png"]
        self.assertEqual((logo.commits, logo.added, logo.deleted, logo.churn), (1, 0, 0, 0))
        self.assertEqual(entries["src/pkg/mod.py"].churn, 7)

    def test_last_commit_index_is_recorded(self) -> None:
        report = rank_churn_hotspots(SAMPLE_LOG)
        entries = {entry.path: entry for entry in report.entries}
        self.assertEqual(entries["src/app.py"].last_commit, 1)
        self.assertEqual(entries["docs/readme.md"].last_commit, 2)

    def test_default_max_files_matches_constant(self) -> None:
        log = "commit:a\n" + "".join(f"1\t0\tf{n:03d}.py\n" for n in range(30))
        report = rank_churn_hotspots(log)
        self.assertEqual(len(report.entries), DEFAULT_MAX_FILES)

    def test_camel_case_alias_points_at_ranker(self) -> None:
        self.assertIs(rank_file_churn_hotspots, rank_churn_hotspots)

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(TypeError):
            rank_churn_hotspots(SAMPLE_LOG, max_files=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            rank_churn_hotspots(SAMPLE_LOG, max_files=2.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            rank_churn_hotspots(SAMPLE_LOG, max_files=-1)
        with self.assertRaises(TypeError):
            rank_churn_hotspots(SAMPLE_LOG, recent_commits="1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            rank_churn_hotspots(SAMPLE_LOG, recent_commits=-1)


class TestFindCoChangePairs(unittest.TestCase):
    def test_ranks_tightly_coupled_pair(self) -> None:
        report = find_co_change_pairs(SAMPLE_LOG)
        self.assertIsInstance(report, CoChangeReport)
        self.assertEqual(len(report.pairs), 1)
        pair = report.pairs[0]
        self.assertIsInstance(pair, CoChangePair)
        self.assertEqual((pair.path_a, pair.path_b), ("src/app.py", "src/util.py"))
        self.assertEqual(pair.support, 2)
        self.assertEqual(pair.union, 2)
        self.assertEqual(pair.jaccard, 1.0)
        self.assertEqual(pair.strength, 1.0)
        self.assertEqual((pair.commits_a, pair.commits_b), (2, 2))

    def test_report_metadata(self) -> None:
        report = find_co_change_pairs(SAMPLE_LOG)
        self.assertEqual(report.commits, 3)
        self.assertEqual(report.files_touched, 3)
        self.assertEqual(report.min_co_changes, DEFAULT_MIN_CO_CHANGES)
        self.assertEqual(report.min_coupling, 0.0)

    def test_single_file_commits_never_pair(self) -> None:
        log = "commit:a\n1\t0\ta.py\ncommit:b\n1\t0\ta.py\ncommit:c\n1\t0\tb.py\n"
        self.assertEqual(find_co_change_pairs(log).pairs, ())

    def test_weak_overlap_is_filtered_by_min_coupling(self) -> None:
        # ``app.py`` and ``util.py`` share one of four commits -> jaccard 1/4.
        log = (
            "commit:a\n1\t0\tapp.py\n1\t0\tutil.py\n"
            "commit:b\n1\t0\tapp.py\n"
            "commit:c\n1\t0\tutil.py\n"
            "commit:d\n1\t0\tapp.py\n"
        )
        loose = find_co_change_pairs(log, min_co_changes=1)
        self.assertEqual(len(loose.pairs), 1)
        self.assertAlmostEqual(loose.pairs[0].jaccard, 1 / 4)
        self.assertEqual(loose.pairs[0].union, 4)
        self.assertEqual(find_co_change_pairs(log, min_co_changes=1, min_coupling=0.5).pairs, ())

    def test_support_threshold_filters_pairs(self) -> None:
        log = "commit:a\n1\t0\ta.py\n1\t0\tb.py\ncommit:b\n1\t0\ta.py\n1\t0\tb.py\n"
        self.assertEqual(len(find_co_change_pairs(log, min_co_changes=2).pairs), 1)
        self.assertEqual(find_co_change_pairs(log, min_co_changes=3).pairs, ())

    def test_strength_prefers_pairs_that_move_together(self) -> None:
        # ``a.py`` lands in every one of the four commits (its own), so it shares
        # one commit with each of ``b.py`` and ``c.py``; those two touch only
        # their single commit and never each other.
        log = (
            "commit:a\n1\t0\ta.py\n1\t0\tb.py\n"
            "commit:b\n1\t0\ta.py\n"
            "commit:c\n1\t0\ta.py\n1\t0\tc.py\n"
            "commit:d\n1\t0\ta.py\n"
        )
        report = find_co_change_pairs(log, min_co_changes=1, min_coupling=0.1)
        self.assertEqual(
            [(pair.path_a, pair.path_b, pair.support, pair.union) for pair in report.pairs],
            [("a.py", "b.py", 1, 4), ("a.py", "c.py", 1, 4)],
        )
        for pair in report.pairs:
            self.assertAlmostEqual(pair.jaccard, 0.25)
            self.assertAlmostEqual(pair.strength, 0.25)
        self.assertEqual(
            [(pair.commits_a, pair.commits_b) for pair in report.pairs],
            [(4, 1), (4, 1)],
        )
        self.assertEqual(find_co_change_pairs(log, min_co_changes=1, min_coupling=0.6).pairs, ())

    def test_pairs_are_sorted_deterministically(self) -> None:
        log = (
            "commit:a\n1\t0\ta.py\n1\t0\tb.py\n1\t0\tc.py\n"
            "commit:b\n1\t0\ta.py\n1\t0\tb.py\n1\t0\tc.py\n"
        )
        report = find_co_change_pairs(log, min_co_changes=1)
        self.assertEqual(
            [(pair.path_a, pair.path_b) for pair in report.pairs],
            [("a.py", "b.py"), ("a.py", "c.py"), ("b.py", "c.py")],
        )

    def test_max_pairs_caps_the_listing(self) -> None:
        log = "commit:a\n1\t0\ta.py\n1\t0\tb.py\n1\t0\tc.py\n"
        report = find_co_change_pairs(log, min_co_changes=1, max_pairs=1)
        self.assertEqual(len(report.pairs), 1)
        self.assertEqual(report.files_touched, 3)
        self.assertEqual(find_co_change_pairs(log, min_co_changes=1, max_pairs=0).pairs, ())

    def test_empty_log_has_no_pairs(self) -> None:
        report = find_co_change_pairs("")
        self.assertEqual(report.pairs, ())
        self.assertEqual(report.commits, 0)

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(TypeError):
            find_co_change_pairs(SAMPLE_LOG, min_co_changes=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            find_co_change_pairs(SAMPLE_LOG, min_co_changes=-1)
        with self.assertRaises(TypeError):
            find_co_change_pairs(SAMPLE_LOG, min_coupling="0.5")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            find_co_change_pairs(SAMPLE_LOG, min_coupling=-0.1)
        with self.assertRaises(ValueError):
            find_co_change_pairs(SAMPLE_LOG, min_coupling=1.5)
        with self.assertRaises(ValueError):
            find_co_change_pairs(SAMPLE_LOG, max_pairs=-1)


class TestRendering(unittest.TestCase):
    def test_markdown_lists_hotspots_and_pairs(self) -> None:
        report = rank_churn_hotspots(SAMPLE_LOG)
        pairs = find_co_change_pairs(SAMPLE_LOG)
        text = render_churn_markdown(report, pairs)
        self.assertIn("## File churn hotspots", text)
        self.assertIn("| `src/app.py` | 2 | 13 | 0 | 13 | yes |", text)
        self.assertIn("## Co-change hotspots", text)
        self.assertIn("| `src/app.py` + `src/util.py` | 2 | 2 | 1.00 | 1.00 |", text)

    def test_markdown_without_pairs_reports_the_section(self) -> None:
        report = rank_churn_hotspots(SAMPLE_LOG)
        text = render_churn_markdown(report)
        self.assertNotIn("## Co-change hotspots", text)
        self.assertIn("No file churn recorded.", render_churn_markdown(rank_churn_hotspots("")))

    def test_markdown_renders_empty_co_change_report(self) -> None:
        empty = find_co_change_pairs("")
        text = render_churn_markdown(rank_churn_hotspots(""), empty)
        self.assertIn("No tightly coupled file pairs recorded.", text)

    def test_markdown_is_deterministic(self) -> None:
        pairs = find_co_change_pairs(SAMPLE_LOG)
        first = render_churn_markdown(rank_churn_hotspots(SAMPLE_LOG), pairs)
        second = render_churn_markdown(rank_churn_hotspots(SAMPLE_LOG), pairs)
        self.assertEqual(first, second)

    def test_markdown_rejects_wrong_types(self) -> None:
        report = rank_churn_hotspots(SAMPLE_LOG)
        with self.assertRaises(TypeError):
            render_churn_markdown("nope")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_churn_markdown(report, {"pairs": []})  # type: ignore[arg-type]

    def test_json_document_is_parseable_and_stable(self) -> None:
        report = rank_churn_hotspots(SAMPLE_LOG)
        pairs = find_co_change_pairs(SAMPLE_LOG)
        payload = json.loads(render_report_json(report, pairs))
        self.assertEqual(payload["churn"]["commits"], 3)
        self.assertEqual(payload["churn"]["total_churn"], 22)
        self.assertEqual(payload["churn"]["entries"][0]["path"], "src/app.py")
        self.assertEqual(payload["co_change"]["pairs"][0]["jaccard"], 1.0)
        self.assertEqual(
            render_report_json(report, pairs),
            render_report_json(rank_churn_hotspots(SAMPLE_LOG), find_co_change_pairs(SAMPLE_LOG)),
        )

    def test_json_without_pairs_omits_co_change(self) -> None:
        payload = json.loads(render_report_json(rank_churn_hotspots(SAMPLE_LOG)))
        self.assertEqual(set(payload), {"churn"})

    def test_text_render_lists_entries(self) -> None:
        text = render_report_text(rank_churn_hotspots(SAMPLE_LOG), find_co_change_pairs(SAMPLE_LOG))
        self.assertIn("File churn hotspots (3 commit(s), 3 file(s) touched)", text)
        self.assertIn("src/app.py: churn 13 (13+ / 0-, 2 commit(s) recent)", text)
        self.assertIn("src/app.py + src/util.py: 2 shared commit(s)", text)

    def test_json_and_text_reject_wrong_types(self) -> None:
        report = rank_churn_hotspots(SAMPLE_LOG)
        with self.assertRaises(TypeError):
            render_report_json(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_report_json(report, {"pairs": []})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_report_text("nope")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_report_text(report, {"pairs": []})  # type: ignore[arg-type]

    def test_graded_label_in_each_renderer(self) -> None:
        report = rank_churn_hotspots(SAMPLE_LOG)
        pairs = find_co_change_pairs(SAMPLE_LOG)
        self.assertEqual(
            json.loads(render_report_json(report, pairs, graded=True))["mode"], "Graded"
        )
        self.assertNotIn("mode", json.loads(render_report_json(report, pairs)))
        self.assertIn("Mode: Graded", render_report_text(report, pairs, graded=True))
        self.assertNotIn("Graded", render_report_text(report, pairs))
        self.assertIn("**Mode:** Graded", render_churn_markdown(report, pairs, graded=True))
        self.assertNotIn("Graded", render_churn_markdown(report, pairs))

    def test_camel_case_alias_for_pair_cap(self) -> None:
        from repo_ready.file_churn_hotspot_ranker import DEFAULT_MAX_CO_CHANGES, DEFAULT_MAX_PAIRS

        self.assertEqual(DEFAULT_MAX_PAIRS, DEFAULT_MAX_CO_CHANGES)


class TestRankerCli(unittest.TestCase):
    def _run(self, argv: list[str], stdin: str = "") -> tuple[int, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(stdin)):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = run_ranker_cli(argv)
        return code, stdout.getvalue()

    def test_json_format_from_stdin(self) -> None:
        code, output = self._run(["--format", "json"], SAMPLE_LOG)
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertEqual(payload["churn"]["entries"][0]["path"], "src/app.py")
        self.assertEqual(payload["co_change"]["pairs"][0]["support"], 2)

    def test_markdown_format(self) -> None:
        code, output = self._run(["--format", "markdown", "--max-files", "1"], SAMPLE_LOG)
        self.assertEqual(code, 0)
        self.assertIn("## File churn hotspots", output)
        self.assertNotIn("docs/readme.md", output)

    def test_text_format_default(self) -> None:
        code, output = self._run([], SAMPLE_LOG)
        self.assertEqual(code, 0)
        self.assertIn("File churn hotspots", output)
        self.assertIn("Co-change hotspots", output)

    def test_reads_log_from_file_argument(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "git.log"
            log_path.write_text(SAMPLE_LOG, encoding="utf-8")
            code, output = self._run([str(log_path), "--format", "json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["churn"]["files_touched"], 3)

    def test_co_change_flags_reach_the_report(self) -> None:
        code, output = self._run(["--format", "json", "--min-co-changes", "3"], SAMPLE_LOG)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["co_change"]["pairs"], [])

    def test_graded_flag_labels_output(self) -> None:
        code, output = self._run(["--format", "json", "--graded"], SAMPLE_LOG)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["mode"], "Graded")
        code, output = self._run(["--graded"], SAMPLE_LOG)
        self.assertEqual(code, 0)
        self.assertIn("Mode: Graded", output)

    def test_pair_cap_flag_reaches_the_report(self) -> None:
        code, output = self._run(["--format", "json", "--max-pairs", "0"], SAMPLE_LOG)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["co_change"]["pairs"], [])

    def test_rejects_invalid_arguments(self) -> None:
        for argv in (["--format", "xml"], ["--max-files", "-1"], ["--min-coupling", "2"]):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
                run_ranker_cli(argv)
            self.assertEqual(caught.exception.code, 2)


class TestDataclasses(unittest.TestCase):
    def test_records_are_immutable(self) -> None:
        entry = FileChurn(path="a.py", commits=1, added=1, deleted=0, churn=1, recent=True, last_commit=0)
        pair = CoChangePair(
            path_a="a.py", path_b="b.py", support=1, union=1,
            jaccard=1.0, strength=1.0, commits_a=1, commits_b=1,
        )
        with self.assertRaises(Exception):
            entry.churn = 5  # type: ignore[misc]
        with self.assertRaises(Exception):
            pair.support = 9  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
