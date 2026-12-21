import unittest

from repo_ready.harness_eval_archetype_stratifier import (
    OVERFLOW_BAND,
    EvalTask,
    StratumKey,
    StratumSummary,
    balanced_sample,
    render_stratum_markdown,
    size_band,
    stratify,
    summarize_strata,
)


def task(task_id: object = "t1", **overrides: object) -> EvalTask:
    values: dict[str, object] = {
        "task_id": task_id,
        "language": "python",
        "changed_lines": 5,
        "verification": "unit",
        "repo_kind": "public repo",
    }
    values.update(overrides)
    return EvalTask(**values)


class TestEvalTask(unittest.TestCase):
    def test_normalizes_fields(self) -> None:
        t = EvalTask(" t1 ", " Python ", 3, "UNIT", "Private Repo")
        self.assertEqual(t.task_id, "t1")
        self.assertEqual(t.language, "python")
        self.assertEqual(t.verification, "unit")
        self.assertEqual(t.repo_kind, "private repo")

    def test_defaults_to_public_repo(self) -> None:
        self.assertEqual(EvalTask("t1", "go", 1, "build").repo_kind, "public repo")

    def test_accepts_symbolic_language_names(self) -> None:
        self.assertEqual(task("t1", language="C++").language, "c++")
        self.assertEqual(task("t2", language="C#").language, "c#")

    def test_rejects_empty_strings(self) -> None:
        for field in ("task_id", "language", "verification", "repo_kind"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                task(**{field: "  "})

    def test_rejects_non_string_fields(self) -> None:
        for field in ("task_id", "language", "verification", "repo_kind"):
            with self.subTest(field=field), self.assertRaises(TypeError):
                task(**{field: 7})

    def test_rejects_invalid_language(self) -> None:
        with self.assertRaises(ValueError):
            task("t1", language="type script")

    def test_rejects_unknown_verification(self) -> None:
        with self.assertRaises(ValueError):
            task("t1", verification="manual")

    def test_rejects_unknown_repo_kind(self) -> None:
        with self.assertRaises(ValueError):
            task("t1", repo_kind="shared repo")

    def test_rejects_bad_changed_lines(self) -> None:
        with self.assertRaises(ValueError):
            task("t1", changed_lines=-1)
        for bad in (True, 1.5, "3"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                task("t1", changed_lines=bad)


class TestSizeBand(unittest.TestCase):
    def test_default_band_boundaries(self) -> None:
        cases = [
            (0, "tiny"),
            (10, "tiny"),
            (11, "small"),
            (50, "small"),
            (51, "medium"),
            (200, "medium"),
            (201, "large"),
            (1000, "large"),
            (1001, OVERFLOW_BAND),
        ]
        for lines, expected in cases:
            with self.subTest(lines=lines):
                self.assertEqual(size_band(lines), expected)

    def test_custom_bands(self) -> None:
        bands = (("short", 20), ("long", 100))
        self.assertEqual(size_band(20, bands), "short")
        self.assertEqual(size_band(21, bands), "long")
        self.assertEqual(size_band(101, bands), OVERFLOW_BAND)

    def test_rejects_invalid_bands(self) -> None:
        invalid = [
            (),
            (("a", 10), ("b", 10)),
            (("a", 10), ("b", 5)),
            (("a", 10), ("a", 20)),
            ((OVERFLOW_BAND, 10),),
            (("a", -1),),
            (("", 10),),
        ]
        for bands in invalid:
            with self.subTest(bands=bands), self.assertRaises(ValueError):
                size_band(1, bands)

    def test_rejects_invalid_lines(self) -> None:
        with self.assertRaises(ValueError):
            size_band(-5)
        with self.assertRaises(TypeError):
            size_band(False)


class TestStratify(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = [
            task("py-b", changed_lines=40),
            task("py-a", changed_lines=3),
            task("py-c", changed_lines=8, repo_kind="private repo"),
            task("go-a", language="go", changed_lines=500, verification="build"),
            task("rs-a", language="rust", changed_lines=2000, verification="lint"),
        ]

    def test_groups_by_archetype_sorted(self) -> None:
        strata = stratify(self.tasks)
        self.assertEqual(
            list(strata),
            [
                StratumKey("go", "large", "build"),
                StratumKey("python", "small", "unit"),
                StratumKey("python", "tiny", "unit"),
                StratumKey("rust", "xlarge", "lint"),
            ],
        )
        tiny = strata[StratumKey("python", "tiny", "unit")]
        self.assertEqual([t.task_id for t in tiny], ["py-a", "py-c"])

    def test_order_independent(self) -> None:
        self.assertEqual(stratify(self.tasks), stratify(reversed(self.tasks)))

    def test_empty_input(self) -> None:
        self.assertEqual(stratify([]), {})

    def test_rejects_duplicate_ids(self) -> None:
        with self.assertRaises(ValueError):
            stratify([task("dup"), task("dup", language="go")])

    def test_rejects_non_task_items(self) -> None:
        with self.assertRaises(TypeError):
            stratify([task("t1"), {"task_id": "t2"}])  # type: ignore[list-item]


class TestBalancedSample(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = [task(f"py-{i:02d}") for i in range(10)] + [
            task("go-1", language="go", verification="build"),
        ]

    def test_caps_each_stratum(self) -> None:
        sample = balanced_sample(self.tasks, per_stratum=3, seed="round-1")
        self.assertEqual(len(sample[StratumKey("python", "tiny", "unit")]), 3)
        self.assertEqual(len(sample[StratumKey("go", "tiny", "build")]), 1)

    def test_deterministic_and_order_independent(self) -> None:
        first = balanced_sample(self.tasks, 4, seed="round-1")
        second = balanced_sample(list(reversed(self.tasks)), 4, seed="round-1")
        self.assertEqual(first, second)

    def test_seed_changes_selection(self) -> None:
        key = StratumKey("python", "tiny", "unit")
        selections = {
            tuple(t.task_id for t in balanced_sample(self.tasks, 3, seed=f"s{i}")[key])
            for i in range(5)
        }
        self.assertGreater(len(selections), 1)

    def test_sample_is_subset_of_stratum(self) -> None:
        key = StratumKey("python", "tiny", "unit")
        picked = balanced_sample(self.tasks, 5, seed="x")[key]
        self.assertEqual(len({t.task_id for t in picked}), 5)
        self.assertTrue(set(picked) <= set(stratify(self.tasks)[key]))

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            balanced_sample(self.tasks, 0)
        with self.assertRaises(TypeError):
            balanced_sample(self.tasks, True)
        with self.assertRaises(TypeError):
            balanced_sample(self.tasks, 1, seed=3)  # type: ignore[arg-type]


class TestSummaryAndMarkdown(unittest.TestCase):
    def setUp(self) -> None:
        self.strata = stratify(
            [
                task("a", repo_kind="public repo"),
                task("b", repo_kind="private repo"),
                task("c", language="go", changed_lines=60, verification="integration"),
            ]
        )

    def test_summarize_counts_repo_kinds(self) -> None:
        self.assertEqual(
            summarize_strata(self.strata),
            [
                StratumSummary(StratumKey("go", "medium", "integration"), 1, 1, 0),
                StratumSummary(StratumKey("python", "tiny", "unit"), 2, 1, 1),
            ],
        )

    def test_markdown_table(self) -> None:
        text = render_stratum_markdown(self.strata)
        self.assertIn("# Graded eval archetype strata", text)
        self.assertIn("| Language | Size band | Verification | Tasks | Public repo | Private repo |", text)
        self.assertIn("| go | medium | integration | 1 | 1 | 0 |", text)
        self.assertIn("| python | tiny | unit | 2 | 1 | 1 |", text)
        self.assertIn("Total tasks: 3", text)
        self.assertTrue(text.endswith("— The Ormas team\n"))
        self.assertEqual(text, render_stratum_markdown(self.strata))

    def test_markdown_empty(self) -> None:
        text = render_stratum_markdown({})
        self.assertIn("| _none_ | | | 0 | 0 | 0 |", text)
        self.assertIn("Total tasks: 0", text)


if __name__ == "__main__":
    unittest.main()
