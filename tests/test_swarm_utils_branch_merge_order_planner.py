import itertools
import unittest

from repo_ready.swarm_utils_branch_merge_order_planner import (
    BranchCandidate,
    MergeOrderError,
    MergePlan,
    MergeStep,
    normalize_path,
    paths_overlap,
    plan_merge_order,
    shared_paths,
)


def _star() -> list[BranchCandidate]:
    # The hub overlaps every leaf; the leaves are mutually independent.
    return [
        BranchCandidate("hub", ("src/core.py", "src/a.py", "src/b.py", "src/c.py")),
        BranchCandidate("leaf-a", ("src/a.py",)),
        BranchCandidate("leaf-b", ("src/b.py",)),
        BranchCandidate("leaf-c", ("src/c.py",)),
    ]


class TestBranchCandidate(unittest.TestCase):
    def test_normalizes_fields(self) -> None:
        branch = BranchCandidate(
            "  feature/public-repo-docs ",
            ("docs\\b.md", "./docs/a.md", "docs/b.md"),
            ("base", " base", "core"),
        )
        self.assertEqual(branch.name, "feature/public-repo-docs")
        self.assertEqual(branch.changed_paths, ("docs/a.md", "docs/b.md"))
        self.assertEqual(branch.depends_on, ("base", "core"))
        self.assertEqual(branch.priority, 0)

    def test_rejects_invalid_values(self) -> None:
        cases = [
            lambda: BranchCandidate(""),
            lambda: BranchCandidate("   "),
            lambda: BranchCandidate(42),  # type: ignore[arg-type]
            lambda: BranchCandidate("a", "src/a.py"),  # type: ignore[arg-type]
            lambda: BranchCandidate("a", 5),  # type: ignore[arg-type]
            lambda: BranchCandidate("a", (1,)),  # type: ignore[arg-type]
            lambda: BranchCandidate("a", (), "b"),  # type: ignore[arg-type]
            lambda: BranchCandidate("a", (), ("",)),
            lambda: BranchCandidate("a", (), ("a",)),
            lambda: BranchCandidate("a", priority=True),
            lambda: BranchCandidate("a", priority="1"),  # type: ignore[arg-type]
            lambda: BranchCandidate("a", ("/etc/passwd",)),
        ]
        for build in cases:
            with self.assertRaises(MergeOrderError):
                build()


class TestPaths(unittest.TestCase):
    def test_normalize_path(self) -> None:
        self.assertEqual(normalize_path("src\\pkg//./mod.py"), "src/pkg/mod.py")
        self.assertEqual(normalize_path(" docs/ "), "docs")

    def test_normalize_path_rejects_invalid(self) -> None:
        for bad in ["", "  ", ".", "./", "/abs/x.py", "C:\\x.py", "../x.py", "a/../b"]:
            with self.assertRaises(MergeOrderError, msg=bad):
                normalize_path(bad)
        with self.assertRaises(MergeOrderError):
            normalize_path(None)  # type: ignore[arg-type]

    def test_paths_overlap(self) -> None:
        self.assertTrue(paths_overlap("src/a.py", "src/a.py"))
        self.assertTrue(paths_overlap("src", "src/a.py"))
        self.assertTrue(paths_overlap("src/a.py", "src/"))
        self.assertFalse(paths_overlap("src/a.py", "src/b.py"))
        self.assertFalse(paths_overlap("src/a", "src/ab.py"))

    def test_shared_paths(self) -> None:
        first = BranchCandidate("one", ("src/a.py", "src/b.py", "docs/x.md"))
        second = BranchCandidate("two", ("src", "tests/t.py"))
        self.assertEqual(shared_paths(first, second), ("src/a.py", "src/b.py"))
        self.assertEqual(shared_paths(second, first), ("src",))


class TestPlanMergeOrder(unittest.TestCase):
    def test_empty_input(self) -> None:
        plan = plan_merge_order([])
        self.assertEqual(plan, MergePlan(()))
        self.assertEqual(plan.order, ())
        self.assertEqual(plan.rebase_count, 0)

    def test_independent_branches_sort_by_name(self) -> None:
        plan = plan_merge_order(
            [
                BranchCandidate("private-repo-sync", ("sync.py",)),
                BranchCandidate("graded-fixes", ("graded.py",)),
                BranchCandidate("public-repo-docs", ("README.md",)),
            ]
        )
        self.assertEqual(
            plan.order, ("graded-fixes", "private-repo-sync", "public-repo-docs")
        )
        self.assertEqual(plan.rebase_count, 0)
        self.assertEqual([step.position for step in plan.steps], [1, 2, 3])

    def test_priority_breaks_ties(self) -> None:
        plan = plan_merge_order(
            [
                BranchCandidate("a", ("a.py",)),
                BranchCandidate("b", ("b.py",), priority=5),
                BranchCandidate("c", ("c.py",), priority=-1),
            ]
        )
        self.assertEqual(plan.order, ("b", "a", "c"))

    def test_hub_lands_last_to_minimize_rebases(self) -> None:
        plan = plan_merge_order(_star())
        self.assertEqual(plan.order, ("leaf-a", "leaf-b", "leaf-c", "hub"))
        self.assertEqual(plan.rebase_count, 1)
        last = plan.steps[-1]
        self.assertEqual(last.conflicts_with, ("leaf-a", "leaf-b", "leaf-c"))
        self.assertEqual(last.shared_paths, ("src/a.py", "src/b.py", "src/c.py"))
        self.assertTrue(last.needs_rebase)
        self.assertFalse(plan.steps[0].needs_rebase)

    def test_fewest_overlaps_land_first(self) -> None:
        plan = plan_merge_order(
            [
                BranchCandidate("a", ("src/x.py",)),
                BranchCandidate("b", ("src/x.py",)),
                BranchCandidate("z", ("docs/z.md",)),
            ]
        )
        self.assertEqual(plan.order, ("z", "a", "b"))
        self.assertEqual(plan.rebase_count, 1)

    def test_clean_branch_preferred_over_higher_priority(self) -> None:
        plan = plan_merge_order(
            [
                BranchCandidate("a", ("src/x.py",)),
                BranchCandidate("b", ("src/x.py",), priority=10),
                BranchCandidate("c", ("src/y.py",), priority=-5),
                BranchCandidate("d", ("src/y.py",), priority=-5),
            ]
        )
        self.assertEqual(plan.order, ("b", "c", "a", "d"))
        self.assertEqual(plan.rebase_count, 2)

    def test_directory_overlap_counts_as_conflict(self) -> None:
        plan = plan_merge_order(
            [
                BranchCandidate("tree", ("src/pkg",)),
                BranchCandidate("file", ("src/pkg/mod.py",)),
            ]
        )
        self.assertEqual(plan.order, ("file", "tree"))
        self.assertEqual(plan.steps[1].conflicts_with, ("file",))
        self.assertEqual(plan.steps[1].shared_paths, ("src/pkg",))

    def test_dependencies_are_respected(self) -> None:
        branches = _star()
        branches[1] = BranchCandidate("leaf-a", ("src/a.py",), ("hub",))
        plan = plan_merge_order(branches)
        self.assertLess(plan.order.index("hub"), plan.order.index("leaf-a"))
        self.assertEqual(plan.order, ("leaf-b", "leaf-c", "hub", "leaf-a"))
        self.assertEqual(plan.rebase_count, 2)

    def test_dependency_chain(self) -> None:
        plan = plan_merge_order(
            [
                BranchCandidate("c", ("c.py",), ("b",)),
                BranchCandidate("b", ("b.py",), ("a",)),
                BranchCandidate("a", ("a.py",), priority=-10),
            ]
        )
        self.assertEqual(plan.order, ("a", "b", "c"))

    def test_result_independent_of_input_order(self) -> None:
        branches = _star() + [
            BranchCandidate("docs", ("docs",), priority=2),
            BranchCandidate("guide", ("docs/guide.md",), ("leaf-b",)),
        ]
        expected = plan_merge_order(branches)
        for permutation in itertools.permutations(branches):
            self.assertEqual(plan_merge_order(permutation), expected)

    def test_accepts_generators(self) -> None:
        plan = plan_merge_order(branch for branch in _star())
        self.assertEqual(plan.rebase_count, 1)

    def test_describe(self) -> None:
        plan = plan_merge_order(
            [
                BranchCandidate("a", ("src/x.py",)),
                BranchCandidate("b", ("src/x.py", "src/y.py")),
            ]
        )
        self.assertEqual(
            plan.describe(),
            "Merge order for 2 branch(es), 1 needing a rebase:\n"
            "  1. a (clean)\n"
            "  2. b (rebase after a: src/x.py)",
        )
        self.assertEqual(MergeStep(3, "c", (), ()).describe(), "3. c (clean)")

    def test_rejects_non_candidates(self) -> None:
        with self.assertRaises(MergeOrderError):
            plan_merge_order(["a"])  # type: ignore[list-item]

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaisesRegex(MergeOrderError, "duplicate"):
            plan_merge_order([BranchCandidate("a"), BranchCandidate(" a ")])

    def test_rejects_unknown_dependency(self) -> None:
        with self.assertRaisesRegex(MergeOrderError, "unknown branch"):
            plan_merge_order([BranchCandidate("a", (), ("missing",))])

    def test_rejects_dependency_cycle(self) -> None:
        with self.assertRaisesRegex(MergeOrderError, "cycle among branches: b, c"):
            plan_merge_order(
                [
                    BranchCandidate("a"),
                    BranchCandidate("b", (), ("c",)),
                    BranchCandidate("c", (), ("b",)),
                ]
            )


if __name__ == "__main__":
    unittest.main()
