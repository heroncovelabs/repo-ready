import itertools
import json
import unittest
from pathlib import Path

from repo_ready.stale_todo_marker_scanner import (
    DEFAULT_MAX_PATHS_PER_TASK,
    DEFAULT_MAX_TASKS,
    MARKERS,
    MAX_MARKER_TEXT_LENGTH,
    MAX_TITLE_LENGTH,
    ROOT_DIRECTORY,
    DirectoryDebt,
    MarkerHit,
    StaleMarkerReport,
    TaskStub,
    build_task_stubs,
    render_markdown,
    scan_stale_todo_markers,
    top_groups,
)

ZERO_TOTALS = {"FIXME": 0, "HACK": 0, "TODO": 0}


def hits_of(files: dict[str, str | bytes]) -> list[tuple[str, int, int, str]]:
    report = scan_stale_todo_markers(files)
    return [
        (hit.path, hit.line, hit.column, hit.marker)
        for group in report.groups
        for hit in group.findings
    ]


class TestTerminology(unittest.TestCase):
    """Every public string stays neutral and readable for any repository owner."""

    def test_module_source_uses_plain_terms(self) -> None:
        import repo_ready.stale_todo_marker_scanner as scanner

        source = Path(scanner.__file__).read_text(encoding="utf-8")
        self.assertIn("standard-library", source)
        self.assertIn("public repo", source)
        self.assertIn("private repo", source)
        self.assertIn("Graded", source)

    def test_docstring_uses_plain_words(self) -> None:
        import repo_ready.stale_todo_marker_scanner as scanner

        doc = scanner.__doc__ or ""
        self.assertIn("TODO", doc)
        self.assertIn("FIXME", doc)
        self.assertIn("HACK", doc)
        self.assertIn("standard-library", doc.lower())

    def test_rendered_output_is_plain_text(self) -> None:
        report = scan_stale_todo_markers(
            {
                "src/app/main.py": "# TODO: tidy this up\n# FIXME: handle empty input\n",
                "docs/readme.md": "HACK: rewrite the intro\n",
            }
        )
        text = render_markdown(report)
        self.assertIn("Stale TODO marker report", text)
        self.assertIn("src/app/main.py", text)

    def test_stub_text_stays_neutral(self) -> None:
        report = scan_stale_todo_markers({"src/a.py": "# TODO: x\n", "src/b.py": "# HACK y\n"})
        for stub in build_task_stubs(report):
            combined = " ".join((stub.title, *stub.acceptance)).lower()
            self.assertTrue(combined.strip())
            self.assertIn("stale marker", combined)


class TestMarkerDetection(unittest.TestCase):
    def test_whole_markers_in_python_comments(self) -> None:
        files = {
            "app/main.py": (
                "# TODO: split this module\n"
                "x = 1  # FIXME off by one\n"
                "# HACK and TODO again\n"
            ),
        }
        self.assertEqual(
            hits_of(files),
            [
                ("app/main.py", 1, 3, "TODO"),
                ("app/main.py", 2, 10, "FIXME"),
                ("app/main.py", 3, 3, "HACK"),
                ("app/main.py", 3, 12, "TODO"),
            ],
        )

    def test_only_whole_upper_case_words_count(self) -> None:
        files = {
            "a.py": (
                "# todo lower case\n"
                "TODOS = []\n"
                "MY_TODO_LIST = []\n"
                "size = 'XXXL'\n"
                "# Fixme mixed case\n"
                "# TODO(tester): real\n"
                "# FIXME: real\n"
            ),
        }
        self.assertEqual(
            hits_of(files),
            [("a.py", 6, 3, "TODO"), ("a.py", 7, 3, "FIXME")],
        )

    def test_markers_in_string_literals_are_ignored(self) -> None:
        files = {
            "a.py": (
                'note = "# TODO inside a string"\n'
                "other = '# HACK also inside'\n"
                "banner = '''\n# FIXME inside a triple-quoted block\n'''\n"
                "real = 1  # TODO after the strings\n"
            ),
        }
        self.assertEqual(hits_of(files), [("a.py", 6, 13, "TODO")])

    def test_hash_inside_string_is_not_a_comment(self) -> None:
        files = {"a.py": 'url = "https://example.test/#TODO"\nvalue = 1  # FIXME later\n'}
        self.assertEqual(hits_of(files), [("a.py", 2, 14, "FIXME")])

    def test_crlf_and_cr_line_endings_are_normalised(self) -> None:
        files = {"a.py": "# TODO one\r\nx = 1\r# FIXME two\r\n"}
        self.assertEqual(
            hits_of(files),
            [("a.py", 1, 3, "TODO"), ("a.py", 3, 3, "FIXME")],
        )

    def test_empty_and_blank_files(self) -> None:
        report = scan_stale_todo_markers({"a.py": "", "b.py": "\n\n", "c.py": "   \n"})
        self.assertEqual(report.total_markers, 0)
        self.assertEqual(report.files_scanned, 3)
        self.assertEqual(report.files_with_markers, 0)
        self.assertEqual(report.groups, ())

    def test_marker_inside_code_is_not_a_comment(self) -> None:
        files = {"a.py": "TODO = 'value'\nFIXME = 1\nHACK = 2\n"}
        self.assertEqual(hits_of(files), [])

    def test_unsupported_suffix_is_read_as_comment_text(self) -> None:
        files = {"notes.md": "TODO: write the guide\nplain line\nFIXME another\n"}
        self.assertEqual(
            hits_of(files),
            [("notes.md", 1, 1, "TODO"), ("notes.md", 3, 1, "FIXME")],
        )

    def test_file_without_suffix_is_read_as_comment_text(self) -> None:
        files = {"Makefile": "build: # TODO build the image\n"}
        self.assertEqual(hits_of(files), [("Makefile", 1, 10, "TODO")])

    def test_suffix_match_is_case_insensitive(self) -> None:
        self.assertEqual(
            hits_of({"A.PY": "# TODO upper\n", "B.TS": "// HACK upper\n"}),
            [("A.PY", 1, 3, "TODO"), ("B.TS", 1, 4, "HACK")],
        )


class TestJavascriptAndTypescriptComments(unittest.TestCase):
    def test_line_and_block_comments(self) -> None:
        files = {
            "a.ts": (
                "const a = 1; // TODO: rename\n"
                "/* FIXME multi-line\n"
                "   HACK inside the block\n"
                "*/\n"
                "// TODO after the block\n"
            ),
        }
        self.assertEqual(
            hits_of(files),
            [
                ("a.ts", 1, 17, "TODO"),
                ("a.ts", 2, 4, "FIXME"),
                ("a.ts", 3, 4, "HACK"),
                ("a.ts", 5, 4, "TODO"),
            ],
        )

    def test_strings_and_template_literals_are_skipped(self) -> None:
        files = {
            "a.js": (
                'const s = "// TODO not a comment";\n'
                "const t = `// FIXME template`;\n"
                "const u = `\n// HACK inside a multi-line template\n`;\n"
                "// TODO real\n"
            ),
        }
        self.assertEqual(hits_of(files), [("a.js", 6, 4, "TODO")])

    def test_line_comment_mentioning_block_open_stays_a_line_comment(self) -> None:
        files = {"a.js": "// TODO open /* but not a block\n// HACK still a comment\n"}
        self.assertEqual(
            hits_of(files),
            [("a.js", 1, 4, "TODO"), ("a.js", 2, 4, "HACK")],
        )

    def test_escaped_quote_does_not_end_a_string(self) -> None:
        files = {"a.js": 'const q = "a \\" // TODO no"; // FIXME yes\n'}
        self.assertEqual(hits_of(files), [("a.js", 1, 33, "FIXME")])

    def test_raw_backtick_strings_in_go_and_rust(self) -> None:
        files = {
            "main.go": "x := `// TODO raw`\n// TODO go comment\n",
            "lib.rs": "let s = `// FIXME raw`;\n// FIXME rs comment\n",
        }
        self.assertEqual(
            hits_of(files),
            [("lib.rs", 2, 4, "FIXME"), ("main.go", 2, 4, "TODO")],
        )

    def test_unclosed_block_comment_runs_to_end_of_file(self) -> None:
        files = {"a.c": "/* TODO open block\nHACK still inside\n"}
        self.assertEqual(
            hits_of(files),
            [("a.c", 1, 4, "TODO"), ("a.c", 2, 1, "HACK")],
        )


class TestShellComments(unittest.TestCase):
    def test_hash_comments_and_inline_comments(self) -> None:
        files = {"run.sh": "#!/bin/sh\n# TODO: fail on errors\nset -e # FIXME inline\n"}
        self.assertEqual(
            hits_of(files),
            [("run.sh", 2, 3, "TODO"), ("run.sh", 3, 10, "FIXME")],
        )

    def test_quoted_strings_are_skipped(self) -> None:
        files = {"run.sh": 'echo "# TODO not a comment"\n# HACK real\n'}
        self.assertEqual(hits_of(files), [("run.sh", 2, 3, "HACK")])

    def test_heredoc_body_is_skipped(self) -> None:
        files = {
            "run.sh": (
                "cat <<EOF\n"
                "# TODO inside heredoc\n"
                "# FIXME also inside\n"
                "EOF\n"
                "# HACK outside\n"
            ),
        }
        self.assertEqual(hits_of(files), [("run.sh", 5, 3, "HACK")])

    def test_heredoc_after_a_comment_is_not_a_heredoc(self) -> None:
        files = {"run.sh": "echo ok # <<EOF\n# TODO real\n"}
        self.assertEqual(hits_of(files), [("run.sh", 2, 3, "TODO")])

    def test_quoted_heredoc_terminator(self) -> None:
        files = {"run.sh": "cat <<'END'\n# TODO skipped\nEND\n# FIXME after\n"}
        self.assertEqual(hits_of(files), [("run.sh", 4, 3, "FIXME")])


class TestTextAndEncoding(unittest.TestCase):
    def test_bytes_are_decoded_as_utf8_with_replacement(self) -> None:
        report = scan_stale_todo_markers(
            {"a.py": b"# TODO caf\xc3\xa9\n", "b.py": b"x = \xff  # HACK\n"}
        )
        self.assertEqual(
            [
                (hit.path, hit.line, hit.column, hit.marker)
                for group in report.groups
                for hit in group.findings
            ],
            [("a.py", 1, 3, "TODO"), ("b.py", 1, 10, "HACK")],
        )

    def test_long_comment_text_is_bounded(self) -> None:
        report = scan_stale_todo_markers({"a.py": "# TODO " + "x" * 400 + "\n"})
        text = report.groups[0].findings[0].text
        self.assertEqual(len(text), MAX_MARKER_TEXT_LENGTH)
        self.assertTrue(text.startswith("# TODO x"))

    def test_comment_text_collapses_whitespace(self) -> None:
        report = scan_stale_todo_markers({"a.py": "#   TODO    tidy\tthis\n"})
        self.assertEqual(report.groups[0].findings[0].text, "# TODO tidy this")

    def test_marker_totals_count_every_occurrence(self) -> None:
        report = scan_stale_todo_markers({"a.py": "# TODO TODO TODO\nFIXME = 1  # FIXME\n"})
        self.assertEqual(report.marker_totals, {"FIXME": 1, "HACK": 0, "TODO": 3})
        self.assertEqual(report.total_markers, 4)


class TestDirectoryGrouping(unittest.TestCase):
    def test_groups_by_directory_and_sorts_hot_first(self) -> None:
        files = {
            "src/app/b.py": "# TODO one\n",
            "src/app/a.py": "# TODO one\n# FIXME two\n",
            "src/lib/util.py": "# HACK only\n",
            "root.py": "# TODO at the root\n",
        }
        report = scan_stale_todo_markers(files)

        self.assertEqual(
            [group.directory for group in report.groups],
            ["src/app", ROOT_DIRECTORY, "src/lib"],
        )
        self.assertEqual(report.groups[0].paths, ("src/app/a.py", "src/app/b.py"))
        self.assertEqual(report.groups[0].total, 3)
        self.assertEqual(report.groups[0].counts, {"FIXME": 1, "HACK": 0, "TODO": 2})
        self.assertEqual(report.groups[1].paths, ("root.py",))

    def test_groups_ties_break_by_directory(self) -> None:
        files = {
            "zeta/a.py": "# TODO a\n",
            "alpha/a.py": "# TODO b\n",
            "mid/a.py": "# TODO c\n",
        }
        report = scan_stale_todo_markers(files)
        self.assertEqual(
            [group.directory for group in report.groups], ["alpha", "mid", "zeta"]
        )

    def test_nested_directories_group_separately(self) -> None:
        files = {
            "a/b/c.py": "# TODO c\n",
            "a/b.py": "# TODO b\n",
            "a.py": "# TODO a\n",
        }
        report = scan_stale_todo_markers(files)
        self.assertEqual(
            [group.directory for group in report.groups], [ROOT_DIRECTORY, "a", "a/b"]
        )

    def test_directory_without_markers_is_not_grouped(self) -> None:
        files = {"clean/a.py": "x = 1\n", "dirty/b.py": "# TODO b\n"}
        report = scan_stale_todo_markers(files)
        self.assertEqual([group.directory for group in report.groups], ["dirty"])
        self.assertEqual(report.files_scanned, 2)
        self.assertEqual(report.files_with_markers, 1)

    def test_findings_are_sorted_by_path_then_position(self) -> None:
        files = {
            "a/b.py": "# TODO one\n# HACK two\n",
            "a/a.py": "# FIXME one\n",
        }
        report = scan_stale_todo_markers(files)
        self.assertEqual(
            [(hit.path, hit.line, hit.marker) for hit in report.groups[0].findings],
            [
                ("a/a.py", 1, "FIXME"),
                ("a/b.py", 1, "TODO"),
                ("a/b.py", 2, "HACK"),
            ],
        )

    def test_output_is_independent_of_input_order(self) -> None:
        items = [
            ("src/b.py", "# TODO b\n"),
            ("src/a.py", "# FIXME a\n# HACK a\n"),
            ("docs/x.md", "TODO doc\n"),
        ]
        expected = scan_stale_todo_markers(dict(items))
        for perm in itertools.permutations(items):
            with self.subTest(order=[path for path, _ in perm]):
                self.assertEqual(scan_stale_todo_markers(dict(perm)), expected)

    def test_path_normalisation_merges_aliases(self) -> None:
        report = scan_stale_todo_markers(
            {"./src/a.py": "# TODO one\n", "src\\a.py": "# FIXME two\n"}
        )
        self.assertEqual(report.files_scanned, 1)
        self.assertEqual(
            [
                (hit.path, hit.line, hit.column, hit.marker)
                for group in report.groups
                for hit in group.findings
            ],
            [("src/a.py", 1, 3, "TODO"), ("src/a.py", 2, 3, "FIXME")],
        )
        self.assertEqual(
            report,
            scan_stale_todo_markers({"src/a.py": "# TODO one\n# FIXME two\n"}),
        )

    def test_backslashes_and_dot_prefixes_normalise(self) -> None:
        report = scan_stale_todo_markers({".\\src\\app\\main.py": "# TODO x\n"})
        hit = report.groups[0].findings[0]
        self.assertEqual(hit.path, "src/app/main.py")
        self.assertEqual(report.groups[0].directory, "src/app")

    def test_repeated_separators_collapse(self) -> None:
        report = scan_stale_todo_markers({"src//app/./main.py": "# TODO x\n"})
        self.assertEqual(report.groups[0].findings[0].path, "src/app/main.py")


class TestReportShape(unittest.TestCase):
    def test_to_dict_is_json_serializable_and_complete(self) -> None:
        report = scan_stale_todo_markers({"src/a.py": "# TODO x\n# FIXME y\n"})
        payload = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(
            payload,
            {
                "files_scanned": 1,
                "files_with_markers": 1,
                "total_markers": 2,
                "marker_totals": {"FIXME": 1, "HACK": 0, "TODO": 1},
                "groups": [
                    {
                        "directory": "src",
                        "paths": ["src/a.py"],
                        "findings": [
                            {
                                "path": "src/a.py",
                                "line": 1,
                                "column": 3,
                                "marker": "TODO",
                                "text": "# TODO x",
                            },
                            {
                                "path": "src/a.py",
                                "line": 2,
                                "column": 3,
                                "marker": "FIXME",
                                "text": "# FIXME y",
                            },
                        ],
                        "counts": {"FIXME": 1, "HACK": 0, "TODO": 1},
                        "total": 2,
                    }
                ],
            },
        )

    def test_empty_input_report(self) -> None:
        report = scan_stale_todo_markers({})
        self.assertEqual(
            report,
            StaleMarkerReport(
                files_scanned=0,
                files_with_markers=0,
                total_markers=0,
                marker_totals=dict(ZERO_TOTALS),
                groups=(),
            ),
        )

    def test_marker_hit_to_dict(self) -> None:
        hit = MarkerHit(path="a.py", line=2, column=3, marker="TODO", text="# TODO x")
        self.assertEqual(
            hit.to_dict(),
            {"path": "a.py", "line": 2, "column": 3, "marker": "TODO", "text": "# TODO x"},
        )

    def test_marker_order_in_totals(self) -> None:
        report = scan_stale_todo_markers({})
        self.assertEqual(tuple(report.marker_totals), MARKERS)


class TestTaskStubs(unittest.TestCase):
    def setUp(self) -> None:
        self.report = scan_stale_todo_markers(
            {
                "src/hot/a.py": "# TODO\n# TODO\n# FIXME\n",
                "src/hot/b.py": "# HACK\n",
                "docs/c.md": "TODO doc\n",
                "lib/d.py": "# TODO lib\n",
            }
        )

    def test_stubs_follow_group_order(self) -> None:
        stubs = build_task_stubs(self.report)
        self.assertEqual([stub.directory for stub in stubs], ["src/hot", "docs", "lib"])
        self.assertEqual([stub.id for stub in stubs], ["TODO-001", "TODO-002", "TODO-003"])

    def test_stub_fields_are_bounded(self) -> None:
        stub = build_task_stubs(self.report)[0]
        self.assertEqual(stub.total, 4)
        self.assertEqual(stub.allowed_paths, ("src/hot/a.py", "src/hot/b.py"))
        self.assertLessEqual(len(stub.title), MAX_TITLE_LENGTH)
        self.assertIn("src/hot", stub.title)
        self.assertTrue(stub.acceptance)

    def test_max_tasks_limits_output(self) -> None:
        self.assertEqual(len(build_task_stubs(self.report, max_tasks=1)), 1)
        self.assertEqual(build_task_stubs(self.report, max_tasks=0), ())
        self.assertEqual(len(build_task_stubs(self.report, max_tasks=99)), 3)

    def test_max_paths_per_task_limits_allowed_paths(self) -> None:
        report = scan_stale_todo_markers(
            {f"src/f{index}.py": "# TODO\n" for index in range(5)}
        )
        stub = build_task_stubs(report, max_paths_per_task=2)[0]
        self.assertEqual(stub.allowed_paths, ("src/f0.py", "src/f1.py"))

    def test_title_is_bounded_for_long_directory(self) -> None:
        deep = "/".join(["segment"] * 12)
        report = scan_stale_todo_markers({f"{deep}/file.py": "# TODO\n"})
        stub = build_task_stubs(report)[0]
        self.assertEqual(len(stub.title), MAX_TITLE_LENGTH)

    def test_stub_to_dict(self) -> None:
        stub = build_task_stubs(self.report, max_tasks=1)[0]
        self.assertEqual(
            stub.to_dict(),
            {
                "id": "TODO-001",
                "directory": "src/hot",
                "title": stub.title,
                "total": 4,
                "allowed_paths": ["src/hot/a.py", "src/hot/b.py"],
                "acceptance": list(stub.acceptance),
            },
        )

    def test_default_limits(self) -> None:
        self.assertEqual(DEFAULT_MAX_TASKS, 5)
        self.assertEqual(DEFAULT_MAX_PATHS_PER_TASK, 10)

    def test_top_groups_helpers(self) -> None:
        self.assertEqual(top_groups(self.report), self.report.groups[:DEFAULT_MAX_TASKS])
        self.assertEqual(top_groups(self.report, limit=1), self.report.groups[:1])
        self.assertEqual(top_groups(self.report, limit=0), ())

    def test_stub_acceptance_is_tuples_of_strings(self) -> None:
        stub = build_task_stubs(self.report)[0]
        self.assertIsInstance(stub, TaskStub)
        self.assertTrue(all(isinstance(item, str) for item in stub.acceptance))


class TestRendering(unittest.TestCase):
    def test_markdown_lists_totals_and_groups(self) -> None:
        report = scan_stale_todo_markers(
            {
                "src/a.py": "# TODO x\n# FIXME y\n",
                "docs/b.md": "HACK doc\n",
            }
        )
        text = render_markdown(report)
        self.assertTrue(text.startswith("# Stale TODO marker report"))
        self.assertIn("| Directory | Markers | FIXME | HACK | TODO |", text)
        self.assertIn("| src | 2 | 1 | 0 | 1 |", text)
        self.assertIn("| docs | 1 | 0 | 1 | 0 |", text)
        self.assertIn("- `src/a.py`", text)
        self.assertIn("- `docs/b.md`", text)
        self.assertTrue(text.endswith("\n"))

    def test_markdown_for_empty_report(self) -> None:
        text = render_markdown(scan_stale_todo_markers({}))
        self.assertIn("_No stale markers found._", text)
        self.assertNotIn("| Directory |", text)

    def test_markdown_is_deterministic(self) -> None:
        report = scan_stale_todo_markers({"b.py": "# TODO\n", "a.py": "# FIXME\n"})
        self.assertEqual(render_markdown(report), render_markdown(report))

    def test_markdown_escapes_pipe_in_directory(self) -> None:
        report = scan_stale_todo_markers({"we|ird/a.py": "# TODO\n"})
        self.assertIn("we\\|ird", render_markdown(report))


class TestInvalidInput(unittest.TestCase):
    def test_files_must_be_a_mapping(self) -> None:
        for bad in (["a.py"], "a.py", 42, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                scan_stale_todo_markers(bad)  # type: ignore[arg-type]

    def test_paths_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            scan_stale_todo_markers({1: "# TODO"})  # type: ignore[dict-item]

    def test_content_must_be_str_or_bytes(self) -> None:
        for bad in (None, 42, ["# TODO"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                scan_stale_todo_markers({"a.py": bad})  # type: ignore[dict-item]

    def test_blank_path_is_rejected(self) -> None:
        for bad in ("", "   ", "\t", "./"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                scan_stale_todo_markers({bad: "# TODO"})

    def test_absolute_and_escaping_paths_are_rejected(self) -> None:
        for bad in ("/etc/passwd", "\\tmp\\a.py", "C:\\repo\\a.py", "../a.py", "a/../../b.py"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                scan_stale_todo_markers({bad: "# TODO"})

    def test_inner_parent_segments_are_collapsed(self) -> None:
        report = scan_stale_todo_markers({"a/../b.py": "# TODO\n"})
        self.assertEqual(report.groups[0].findings[0].path, "b.py")

    def test_build_task_stubs_requires_a_report(self) -> None:
        with self.assertRaises(TypeError):
            build_task_stubs({"groups": ()})  # type: ignore[arg-type]

    def test_render_markdown_requires_a_report(self) -> None:
        with self.assertRaises(TypeError):
            render_markdown({})  # type: ignore[arg-type]

    def test_limits_must_be_integers(self) -> None:
        report = scan_stale_todo_markers({})
        for bad in ("3", 1.5, True, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                build_task_stubs(report, max_tasks=bad)  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                build_task_stubs(report, max_paths_per_task=bad)  # type: ignore[arg-type]

    def test_negative_limits_are_rejected(self) -> None:
        report = scan_stale_todo_markers({})
        with self.assertRaises(ValueError):
            build_task_stubs(report, max_tasks=-1)
        with self.assertRaises(ValueError):
            build_task_stubs(report, max_paths_per_task=-1)

    def test_top_groups_limit_validation(self) -> None:
        report = scan_stale_todo_markers({})
        with self.assertRaises(TypeError):
            top_groups(report, limit="1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            top_groups(report, limit=-1)


class TestPublicSurface(unittest.TestCase):
    def test_exported_names_are_importable(self) -> None:
        import repo_ready.stale_todo_marker_scanner as scanner

        for name in scanner.__all__:
            with self.subTest(name=name):
                self.assertTrue(hasattr(scanner, name))

    def test_group_dataclass_is_frozen(self) -> None:
        report = scan_stale_todo_markers({"src/a.py": "# TODO\n"})
        group = report.groups[0]
        self.assertIsInstance(group, DirectoryDebt)
        with self.assertRaises(Exception):
            group.directory = "other"  # type: ignore[misc]

    def test_report_dataclass_is_frozen(self) -> None:
        report = scan_stale_todo_markers({})
        with self.assertRaises(Exception):
            report.total_markers = 1  # type: ignore[misc]

    def test_scan_is_pure(self) -> None:
        files = {"src/a.py": "# TODO\n"}
        snapshot = dict(files)
        scan_stale_todo_markers(files)
        self.assertEqual(files, snapshot)


if __name__ == "__main__":
    unittest.main()
