import dataclasses
import itertools
import unittest

from repo_ready.upgrade_wave_planner import (
    BacklogItem,
    UpgradeWave,
    UpgradeWavePlan,
    parse_backlog_item,
    plan_upgrade_waves,
)
from repo_ready.worktree_plan import paths_overlap


def item(item_id: str, *paths: str, depends_on=(), priority: int = 0) -> dict:
    return {
        "id": item_id,
        "allowed_paths": list(paths),
        "depends_on": list(depends_on),
        "priority": priority,
    }


def wave_ids(plan: UpgradeWavePlan) -> list[tuple[str, ...]]:
    return [wave.item_ids for wave in plan.waves]


class TestParseBacklogItem(unittest.TestCase):
    def test_normalizes_paths_and_dependencies(self) -> None:
        parsed = parse_backlog_item(
            {
                "id": "a",
                "allowed_paths": ["src/b/", "src\\a", "./src/a"],
                "depends_on": ["z", "y", "z"],
            }
        )
        self.assertEqual(parsed, BacklogItem("a", ("src/a", "src/b"), ("y", "z"), 0))

    def test_optional_fields_default(self) -> None:
        parsed = parse_backlog_item({"id": "a", "allowed_paths": ["docs"]})
        self.assertEqual(parsed.depends_on, ())
        self.assertEqual(parsed.priority, 0)

    def test_is_frozen(self) -> None:
        parsed = parse_backlog_item(item("a", "src"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            parsed.id = "b"  # type: ignore[misc]

    def test_rejects_type_errors(self) -> None:
        for bad in (
            ["a"],
            {"allowed_paths": ["src"]},
            {"id": 3, "allowed_paths": ["src"]},
            {"id": "a", "allowed_paths": "src"},
            {"id": "a", "allowed_paths": [1]},
            {"id": "a", "allowed_paths": ["src"], "depends_on": "b"},
            {"id": "a", "allowed_paths": ["src"], "priority": "high"},
            {"id": "a", "allowed_paths": ["src"], "priority": True},
        ):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_backlog_item(bad)  # type: ignore[arg-type]

    def test_rejects_value_errors(self) -> None:
        for bad in (
            {"id": "", "allowed_paths": ["src"]},
            {"id": "a"},
            {"id": "a", "allowed_paths": []},
            {"id": "a", "allowed_paths": ["/etc"]},
            {"id": "a", "allowed_paths": ["../outside"]},
            {"id": "a", "allowed_paths": ["src"], "depends_on": [""]},
            {"id": "a", "allowed_paths": ["src"], "depends_on": ["a"]},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_backlog_item(bad)


class TestPlanUpgradeWaves(unittest.TestCase):
    def test_empty_backlog(self) -> None:
        plan = plan_upgrade_waves([])
        self.assertEqual(plan.waves, ())
        self.assertEqual(plan.item_count, 0)
        self.assertEqual(plan.to_dict(), {"wave_count": 0, "item_count": 0, "waves": []})

    def test_disjoint_items_share_one_wave(self) -> None:
        plan = plan_upgrade_waves([item("b", "tests"), item("a", "src"), item("c", "docs")])
        self.assertEqual(
            plan.waves, (UpgradeWave(0, ("a", "b", "c"), ("docs", "src", "tests")),)
        )

    def test_overlapping_paths_are_split(self) -> None:
        plan = plan_upgrade_waves(
            [item("a", "src"), item("b", "src/pkg/mod.py"), item("c", "src/*.py"), item("d", "docs")]
        )
        self.assertEqual(wave_ids(plan), [("a", "d"), ("b",), ("c",)])

    def test_sibling_prefixes_do_not_overlap(self) -> None:
        plan = plan_upgrade_waves([item("a", "src/a"), item("b", "src/ab")])
        self.assertEqual(wave_ids(plan), [("a", "b")])

    def test_root_path_runs_alone(self) -> None:
        plan = plan_upgrade_waves([item("all", "."), item("a", "src"), item("b", "docs")])
        self.assertEqual(wave_ids(plan), [("a", "b"), ("all",)])

    def test_dependencies_run_in_later_waves(self) -> None:
        plan = plan_upgrade_waves(
            [
                item("deploy", "deploy", depends_on=["build", "lint"]),
                item("build", "build"),
                item("lint", "lint"),
                item("docs", "docs", depends_on=["build"]),
            ]
        )
        self.assertEqual(wave_ids(plan), [("build", "lint"), ("deploy", "docs")])
        self.assertEqual(plan.wave_of("deploy"), 1)

    def test_backfills_earlier_wave_after_dependencies(self) -> None:
        plan = plan_upgrade_waves(
            [
                item("a", "src"),
                item("b", "src/x", depends_on=["a"]),
                item("c", "src/y", depends_on=["a"]),
                item("d", "docs", depends_on=["a"]),
            ]
        )
        self.assertEqual(wave_ids(plan), [("a",), ("b", "c", "d")])

    def test_priority_wins_contested_paths(self) -> None:
        plan = plan_upgrade_waves(
            [item("a", "src"), item("b", "src", priority=5), item("c", "src", priority=1)]
        )
        self.assertEqual(wave_ids(plan), [("b",), ("c",), ("a",)])

    def test_max_parallel_limits_wave_size(self) -> None:
        backlog = [item(name, name) for name in "abcde"]
        plan = plan_upgrade_waves(backlog, max_parallel=2)
        self.assertEqual(wave_ids(plan), [("a", "b"), ("c", "d"), ("e",)])
        self.assertEqual(len(plan_upgrade_waves(backlog).waves), 1)

    def test_accepts_backlog_items_and_generators(self) -> None:
        items = (BacklogItem(name, (name,)) for name in ("b", "a"))
        self.assertEqual(wave_ids(plan_upgrade_waves(items)), [("a", "b")])

    def test_invariants_hold_and_result_is_order_independent(self) -> None:
        backlog = [
            item("core", "src/core"),
            item("api", "src/api", depends_on=["core"]),
            item("cli", "src/cli.py", depends_on=["core"], priority=2),
            item("pkg", "src", priority=1),
            item("docs", "docs/**"),
            item("guide", "docs/guide.md", depends_on=["docs"]),
            item("ci", ".github", "tox.ini"),
        ]
        expected = plan_upgrade_waves(backlog, max_parallel=3)
        for perm in itertools.permutations(backlog):
            self.assertEqual(plan_upgrade_waves(perm, max_parallel=3), expected)

        by_id = {raw["id"]: parse_backlog_item(raw) for raw in backlog}
        self.assertEqual(expected.item_count, len(backlog))
        self.assertEqual([wave.index for wave in expected.waves], list(range(len(expected.waves))))
        for wave in expected.waves:
            self.assertLessEqual(len(wave.item_ids), 3)
            for left, right in itertools.combinations(wave.item_ids, 2):
                for a, b in itertools.product(by_id[left].allowed_paths, by_id[right].allowed_paths):
                    self.assertFalse(paths_overlap(a, b), (left, right))
            for item_id in wave.item_ids:
                for dep in by_id[item_id].depends_on:
                    self.assertLess(expected.wave_of(dep), wave.index)

    def test_to_dict(self) -> None:
        plan = plan_upgrade_waves([item("a", "src", "docs"), item("b", "src/x")])
        self.assertEqual(
            plan.to_dict(),
            {
                "wave_count": 2,
                "item_count": 2,
                "waves": [
                    {"index": 0, "item_ids": ["a"], "allowed_paths": ["docs", "src"]},
                    {"index": 1, "item_ids": ["b"], "allowed_paths": ["src/x"]},
                ],
            },
        )

    def test_wave_of_unknown_item(self) -> None:
        with self.assertRaises(KeyError):
            plan_upgrade_waves([item("a", "src")]).wave_of("missing")

    def test_rejects_duplicate_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            plan_upgrade_waves([item("a", "src"), item("a", "docs")])

    def test_rejects_unknown_dependency(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown item 'ghost'"):
            plan_upgrade_waves([item("a", "src", depends_on=["ghost"])])

    def test_rejects_cycles(self) -> None:
        with self.assertRaisesRegex(ValueError, "cycle blocks items: a, b, c"):
            plan_upgrade_waves(
                [
                    item("a", "a", depends_on=["c"]),
                    item("b", "b", depends_on=["a"]),
                    item("c", "c", depends_on=["b"]),
                    item("d", "d"),
                ]
            )

    def test_rejects_invalid_arguments(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                plan_upgrade_waves([], max_parallel=bad)
        for bad in (1.5, True, "2"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                plan_upgrade_waves([], max_parallel=bad)  # type: ignore[arg-type]
        for bad in ("abc", {"id": "a", "allowed_paths": ["src"]}, [3]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                plan_upgrade_waves(bad)  # type: ignore[arg-type]

    def test_long_chain_does_not_recurse(self) -> None:
        backlog = [item("t0000", "p0000")] + [
            item(f"t{i:04d}", f"p{i:04d}", depends_on=[f"t{i - 1:04d}"]) for i in range(1, 2000)
        ]
        plan = plan_upgrade_waves(backlog)
        self.assertEqual(len(plan.waves), 2000)
        self.assertEqual(plan.wave_of("t1999"), 1999)


if __name__ == "__main__":
    unittest.main()
