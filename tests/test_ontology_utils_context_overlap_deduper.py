import itertools
import unittest

from repo_ready.ontology_utils_context_overlap_deduper import (
    DedupeResult,
    ExcerptRange,
    ExcerptRangeError,
    dedupe_ranges,
    normalize_path,
    render_excerpts,
)


def _source(line_count: int, prefix: str = "line") -> str:
    return "\n".join(f"{prefix} {n}" for n in range(1, line_count + 1)) + "\n"


class TestNormalizePath(unittest.TestCase):
    def test_normalizes_separators_and_dots(self) -> None:
        self.assertEqual(normalize_path("./src//a.py"), "src/a.py")
        self.assertEqual(normalize_path("src\\pkg\\a.py"), "src/pkg/a.py")
        self.assertEqual(normalize_path("  docs/x.md  "), "docs/x.md")

    def test_rejects_invalid_paths(self) -> None:
        for bad in ("", "   ", ".", "/etc/passwd", "\\abs", "C:\\x", "../x", "a/../../x"):
            with self.subTest(bad=bad), self.assertRaises(ExcerptRangeError):
                normalize_path(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(ExcerptRangeError):
            normalize_path(None)  # type: ignore[arg-type]


class TestExcerptRange(unittest.TestCase):
    def test_normalizes_path_and_reports_size(self) -> None:
        item = ExcerptRange("./src/a.py", 3, 7)
        self.assertEqual(item.path, "src/a.py")
        self.assertEqual(item.line_count, 5)
        self.assertEqual(item.label(), "src/a.py:3-7")

    def test_single_line_range_is_valid(self) -> None:
        self.assertEqual(ExcerptRange("a.py", 4, 4).line_count, 1)

    def test_rejects_invalid_bounds(self) -> None:
        cases = [(0, 3), (-1, 2), (5, 4), (1, 0)]
        for start, end in cases:
            with self.subTest(start=start, end=end), self.assertRaises(ExcerptRangeError):
                ExcerptRange("a.py", start, end)

    def test_rejects_non_int_bounds(self) -> None:
        for start, end in [(True, 2), (1, 2.0), ("1", 2), (1, None)]:
            with self.subTest(start=start, end=end), self.assertRaises(ExcerptRangeError):
                ExcerptRange("a.py", start, end)  # type: ignore[arg-type]


class TestDedupeRanges(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(dedupe_ranges([]), DedupeResult((), 0, 0))

    def test_merges_partial_overlap(self) -> None:
        result = dedupe_ranges([ExcerptRange("a.py", 10, 30), ExcerptRange("a.py", 25, 40)])
        self.assertEqual(result.ranges, (ExcerptRange("a.py", 10, 40),))
        self.assertEqual(result.requested_lines, 37)
        self.assertEqual(result.kept_lines, 31)
        self.assertEqual(result.redundant_lines, 6)

    def test_drops_contained_and_duplicate_ranges(self) -> None:
        result = dedupe_ranges(
            [
                ExcerptRange("a.py", 1, 20),
                ExcerptRange("a.py", 5, 8),
                ExcerptRange("./a.py", 1, 20),
            ]
        )
        self.assertEqual(result.ranges, (ExcerptRange("a.py", 1, 20),))
        self.assertEqual(result.redundant_lines, 24)

    def test_adjacent_ranges_merge_by_default(self) -> None:
        ranges = [ExcerptRange("a.py", 1, 5), ExcerptRange("a.py", 6, 9)]
        self.assertEqual(dedupe_ranges(ranges).ranges, (ExcerptRange("a.py", 1, 9),))
        self.assertEqual(dedupe_ranges(ranges).redundant_lines, 0)

    def test_adjacent_ranges_kept_apart_when_disabled(self) -> None:
        ranges = [ExcerptRange("a.py", 1, 5), ExcerptRange("a.py", 6, 9)]
        result = dedupe_ranges(ranges, merge_adjacent=False)
        self.assertEqual(result.ranges, tuple(ranges))
        overlapping = [ExcerptRange("a.py", 1, 5), ExcerptRange("a.py", 5, 9)]
        self.assertEqual(
            dedupe_ranges(overlapping, merge_adjacent=False).ranges,
            (ExcerptRange("a.py", 1, 9),),
        )

    def test_disjoint_ranges_are_kept(self) -> None:
        ranges = [ExcerptRange("a.py", 1, 3), ExcerptRange("a.py", 10, 12)]
        result = dedupe_ranges(ranges)
        self.assertEqual(result.ranges, tuple(ranges))
        self.assertEqual(result.redundant_lines, 0)

    def test_never_merges_across_files(self) -> None:
        result = dedupe_ranges(
            [
                ExcerptRange("public_repo/b.py", 1, 10),
                ExcerptRange("private_repo/a.py", 5, 15),
                ExcerptRange("public_repo/b.py", 8, 12),
            ]
        )
        self.assertEqual(
            result.ranges,
            (
                ExcerptRange("private_repo/a.py", 5, 15),
                ExcerptRange("public_repo/b.py", 1, 12),
            ),
        )

    def test_chain_of_overlaps_collapses(self) -> None:
        ranges = [ExcerptRange("a.py", n, n + 2) for n in (1, 3, 5, 7)]
        self.assertEqual(dedupe_ranges(ranges).ranges, (ExcerptRange("a.py", 1, 9),))

    def test_output_is_independent_of_input_order(self) -> None:
        ranges = [
            ExcerptRange("b.py", 4, 9),
            ExcerptRange("a.py", 20, 25),
            ExcerptRange("a.py", 1, 10),
            ExcerptRange("b.py", 1, 3),
            ExcerptRange("a.py", 8, 12),
        ]
        expected = dedupe_ranges(ranges)
        self.assertEqual(
            expected.ranges,
            (
                ExcerptRange("a.py", 1, 12),
                ExcerptRange("a.py", 20, 25),
                ExcerptRange("b.py", 1, 9),
            ),
        )
        for perm in itertools.permutations(ranges):
            with self.subTest(perm=perm):
                self.assertEqual(dedupe_ranges(perm), expected)

    def test_accepts_generator(self) -> None:
        result = dedupe_ranges(ExcerptRange("a.py", n, n) for n in (3, 1, 2))
        self.assertEqual(result.ranges, (ExcerptRange("a.py", 1, 3),))

    def test_rejects_invalid_input(self) -> None:
        for bad in (None, 5, "a.py:1-2", b"x"):
            with self.subTest(bad=bad), self.assertRaises(ExcerptRangeError):
                dedupe_ranges(bad)  # type: ignore[arg-type]
        with self.assertRaises(ExcerptRangeError):
            dedupe_ranges([("a.py", 1, 2)])  # type: ignore[list-item]


class TestRenderExcerpts(unittest.TestCase):
    def test_renders_merged_excerpts_with_headers(self) -> None:
        sources = {"src/a.py": _source(10), "src/b.py": _source(3, "b")}
        text = render_excerpts(
            [
                ExcerptRange("src/b.py", 2, 3),
                ExcerptRange("src/a.py", 2, 4),
                ExcerptRange("src/a.py", 3, 5),
            ],
            sources,
        )
        self.assertEqual(
            text,
            "# src/a.py:2-5\nline 2\nline 3\nline 4\nline 5\n\n# src/b.py:2-3\nb 2\nb 3",
        )

    def test_no_line_is_repeated(self) -> None:
        sources = {"a.py": _source(50)}
        ranges = [ExcerptRange("a.py", s, s + 9) for s in (1, 5, 12, 30, 35)]
        body = [
            line
            for line in render_excerpts(ranges, sources).splitlines()
            if line.startswith("line ")
        ]
        self.assertEqual(len(body), len(set(body)))
        self.assertEqual(len(body), dedupe_ranges(ranges).kept_lines)

    def test_source_keys_are_normalized(self) -> None:
        text = render_excerpts([ExcerptRange("src/a.py", 1, 1)], {"./src\\a.py": "x = 1\n"})
        self.assertEqual(text, "# src/a.py:1-1\nx = 1")

    def test_empty_ranges_render_empty_text(self) -> None:
        self.assertEqual(render_excerpts([], {"a.py": "x\n"}), "")

    def test_missing_source_raises(self) -> None:
        with self.assertRaisesRegex(ExcerptRangeError, "no source text"):
            render_excerpts([ExcerptRange("a.py", 1, 1)], {"b.py": "x\n"})

    def test_range_past_end_of_file_raises(self) -> None:
        with self.assertRaisesRegex(ExcerptRangeError, "exceeds file length"):
            render_excerpts([ExcerptRange("a.py", 2, 4)], {"a.py": _source(3)})

    def test_rejects_invalid_sources(self) -> None:
        with self.assertRaises(ExcerptRangeError):
            render_excerpts([], [("a.py", "x")])  # type: ignore[arg-type]
        with self.assertRaises(ExcerptRangeError):
            render_excerpts([], {"a.py": b"x"})  # type: ignore[dict-item]
        with self.assertRaises(ExcerptRangeError):
            render_excerpts([], {"../a.py": "x"})


if __name__ == "__main__":
    unittest.main()
