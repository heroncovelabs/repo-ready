import json
import unittest

from repo_ready.test_coverage_baseline_diff import (
    CoverageDelta,
    compare_coverage_baselines,
    format_coverage_diff_md,
    parse_coverage_report,
)


def _cobertura(classes: dict[str, dict[int, int]]) -> str:
    parts = ['<?xml version="1.0" ?>', '<coverage line-rate="0"><packages><package name="p">']
    parts.append("<classes>")
    for filename, lines in classes.items():
        parts.append(f'<class name="c" filename="{filename}"><lines>')
        parts.extend(f'<line number="{n}" hits="{h}"/>' for n, h in lines.items())
        parts.append("</lines></class>")
    parts.append("</classes></package></packages></coverage>")
    return "\n".join(parts)


def _lcov(files: dict[str, dict[int, int]]) -> str:
    out = ["TN:"]
    for path, lines in files.items():
        out.append(f"SF:{path}")
        out.extend(f"DA:{n},{h}" for n, h in lines.items())
        out.append("end_of_record")
    return "\n".join(out) + "\n"


def _json(files: dict[str, tuple[list[int], list[int]]]) -> dict:
    return {
        "meta": {"version": "7.4"},
        "files": {
            path: {"executed_lines": executed, "missing_lines": missing}
            for path, (executed, missing) in files.items()
        },
    }


class TestParseCoverageReport(unittest.TestCase):
    def test_cobertura(self) -> None:
        parsed = parse_coverage_report(_cobertura({"src/a.py": {1: 3, 2: 0, 3: 1}}))
        self.assertEqual(parsed, {"src/a.py": (frozenset({1, 3}), frozenset({2}))})

    def test_cobertura_merges_classes_sharing_a_file(self) -> None:
        report = (
            "<coverage><packages><package><classes>"
            '<class filename="a.py"><lines><line number="1" hits="0"/>'
            '<line number="2" hits="0"/></lines></class>'
            '<class filename="a.py"><lines><line number="1" hits="2"/></lines></class>'
            '<class filename="b.py"/>'
            "</classes></package></packages></coverage>"
        )
        self.assertEqual(
            parse_coverage_report(report),
            {"a.py": (frozenset({1}), frozenset({2})), "b.py": (frozenset(), frozenset())},
        )

    def test_lcov_ignores_checksums_and_other_records(self) -> None:
        report = "TN:x\nSF:./src/a.py\nFN:1,f\nDA:1,4,abc\nDA:2,0\nLF:2\nLH:1\nend_of_record\n"
        self.assertEqual(
            parse_coverage_report(report),
            {"src/a.py": (frozenset({1}), frozenset({2}))},
        )

    def test_json_text_and_mapping_agree(self) -> None:
        data = _json({"src\\a.py": ([1, 2], [3])})
        expected = {"src/a.py": (frozenset({1, 2}), frozenset({3}))}
        self.assertEqual(parse_coverage_report(data), expected)
        self.assertEqual(parse_coverage_report("  \n" + json.dumps(data)), expected)

    def test_empty_lcov_text_has_no_files(self) -> None:
        self.assertEqual(parse_coverage_report(""), {})

    def test_malformed_inputs_raise_value_error(self) -> None:
        bad = [
            "<coverage><unclosed>",
            "{not json",
            '{"no_files": {}}',
            "DA:1,1\n",
            "SF:a.py\nDA:1\n",
            "SF:a.py\nDA:x,1\n",
            "SF:a.py\nDA:1,-1\n",
            "SF:\nDA:1,1\n",
            '<coverage><class filename="a.py"><lines><line number="1"/></lines></class></coverage>',
        ]
        for report in bad:
            with self.subTest(report=report), self.assertRaises(ValueError):
                parse_coverage_report(report)

    def test_rejects_non_text_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_coverage_report(b"SF:a.py")  # type: ignore[arg-type]


class TestCompareCoverageBaselines(unittest.TestCase):
    def test_improvement_is_ok(self) -> None:
        delta = compare_coverage_baselines(
            _lcov({"a.py": {1: 1, 2: 0}}), _lcov({"a.py": {1: 1, 2: 5}})
        )
        self.assertIsInstance(delta, CoverageDelta)
        self.assertTrue(delta.ok)
        (item,) = delta.files
        self.assertEqual(
            (item.before_covered, item.before_total, item.after_covered, item.after_total),
            (1, 2, 2, 2),
        )
        self.assertEqual(item.status, "ok")
        self.assertEqual(item.newly_uncovered, ())

    def test_regression_in_touched_file(self) -> None:
        before = _cobertura({"a.py": {1: 1, 2: 1, 3: 0}})
        after = _cobertura({"a.py": {1: 0, 2: 0, 3: 1}})
        delta = compare_coverage_baselines(before, after)
        self.assertFalse(delta.ok)
        self.assertEqual(delta.regressions, ("a.py",))
        self.assertEqual(delta.files[0].newly_uncovered, (1, 2))
        self.assertEqual((delta.files[0].before_uncovered, delta.files[0].after_uncovered), (1, 2))

    def test_untouched_file_cannot_regress(self) -> None:
        before = _lcov({"a.py": {1: 1}, "b.py": {1: 1}})
        after = _lcov({"a.py": {1: 0}, "b.py": {1: 0}})
        delta = compare_coverage_baselines(before, after, touched=["./b.py"])
        self.assertEqual(delta.regressions, ("b.py",))
        self.assertEqual([f.status for f in delta.files], ["ok", "regressed"])
        self.assertTrue(compare_coverage_baselines(before, after, touched=[]).ok)

    def test_shifted_lines_with_same_uncovered_count_is_ok(self) -> None:
        delta = compare_coverage_baselines(
            _json({"a.py": ([1, 2], [3])}), _json({"a.py": ([1, 2, 3], [4])})
        )
        self.assertTrue(delta.ok)
        self.assertEqual(delta.files[0].newly_uncovered, (4,))

    def test_added_and_removed_files(self) -> None:
        before = _json({"old.py": ([], [1, 2])})
        after = _json({"new.py": ([1, 2], []), "new_gap.py": ([1], [2])})
        delta = compare_coverage_baselines(before, after)
        self.assertEqual(
            [(f.path, f.status) for f in delta.files],
            [("new.py", "added"), ("new_gap.py", "regressed"), ("old.py", "removed")],
        )
        self.assertEqual(
            (delta.before_covered, delta.before_total, delta.after_covered, delta.after_total),
            (0, 2, 3, 4),
        )

    def test_mixed_formats_and_sorted_output(self) -> None:
        before = _cobertura({"z.py": {1: 1}, "a.py": {1: 1}})
        after = _json({"z.py": ([1], []), "a.py": ([1], [])})
        delta = compare_coverage_baselines(before, after)
        self.assertEqual([f.path for f in delta.files], ["a.py", "z.py"])
        self.assertTrue(delta.ok)

    def test_empty_reports(self) -> None:
        delta = compare_coverage_baselines("", {"files": {}})
        self.assertEqual(delta.files, ())
        self.assertTrue(delta.ok)


class TestFormatCoverageDiffMd(unittest.TestCase):
    def test_pass_table(self) -> None:
        delta = compare_coverage_baselines(
            _lcov({"a.py": {1: 1, 2: 0, 3: 0, 4: 1}}), _lcov({"a.py": {1: 1, 2: 1, 3: 0, 4: 1}})
        )
        self.assertEqual(
            format_coverage_diff_md(delta),
            "## Coverage baseline diff\n"
            "\n"
            "**Status:** PASS - no uncovered regressions in touched files\n"
            "\n"
            "| File | Before | After | Delta (pp) | Uncovered Δ | Status |\n"
            "| --- | ---: | ---: | ---: | ---: | --- |\n"
            "| `a.py` | 50.00% (2/4) | 75.00% (3/4) | +25.00 | -1 | ok |\n"
            "| **Total** | 50.00% (2/4) | 75.00% (3/4) | +25.00 | -1 | ok |\n",
        )

    def test_fail_report_lists_regressions(self) -> None:
        before = _json({"a.py": ([1, 2, 3], []), "gone.py": ([1], [])})
        after = _json({"a.py": ([1], [2, 3])})
        text = format_coverage_diff_md(compare_coverage_baselines(before, after))
        self.assertIn("**Status:** FAIL - 1 touched file(s) regressed", text)
        self.assertIn("| `a.py` | 100.00% (3/3) | 33.33% (1/3) | -66.67 | +2 | regressed |", text)
        self.assertIn("| `gone.py` | 100.00% (1/1) | n/a | n/a | +0 | removed |", text)
        self.assertIn("| **Total** | 100.00% (4/4) | 33.33% (1/3) | -66.67 | +2 | regressed |", text)
        self.assertTrue(
            text.endswith(
                "### Regressions\n\n- `a.py`: uncovered lines 0 -> 2; newly uncovered: 2, 3\n"
            )
        )

    def test_deleted_covered_lines_alone_do_not_regress(self) -> None:
        delta = compare_coverage_baselines(
            _json({"a.py": ([2], [1])}), _json({"a.py": ([], [1])})
        )
        self.assertTrue(delta.ok)
        self.assertIn("| `a.py` | 50.00% (1/2) | 0.00% (0/1) | -50.00 | +0 | ok |", format_coverage_diff_md(delta))

    def test_pipe_in_path_is_escaped(self) -> None:
        delta = compare_coverage_baselines(_json({}), _json({"a|b.py": ([1], [])}))
        self.assertIn("| `a\\|b.py` | n/a | 100.00% (1/1) | n/a | +0 | added |", format_coverage_diff_md(delta))

    def test_output_is_deterministic(self) -> None:
        before = _lcov({"b.py": {1: 1}, "a.py": {2: 0, 1: 1}})
        after = _lcov({"a.py": {1: 0, 2: 0}, "b.py": {1: 1}})
        first = format_coverage_diff_md(compare_coverage_baselines(before, after))
        second = format_coverage_diff_md(compare_coverage_baselines(before, after))
        self.assertEqual(first, second)
        self.assertLess(first.index("`a.py`"), first.index("`b.py`"))


if __name__ == "__main__":
    unittest.main()
