import itertools
import unittest

from repo_ready.monorepo_affected_graph import (
    DependencyCycleError,
    WorkspacePackage,
    compute_affected_packages,
    topological_wave_order,
)


def pkg(name: str, path: str, *dependencies: str) -> WorkspacePackage:
    return WorkspacePackage(name=name, path=path, dependencies=tuple(dependencies))


# utils <- core <- api <- web, core <- cli; docs is standalone.
WORKSPACE = (
    pkg("utils", "packages/utils"),
    pkg("core", "packages/core", "utils"),
    pkg("api", "apps/api", "core"),
    pkg("cli", "apps/cli", "core"),
    pkg("web", "apps/web", "api"),
    pkg("docs", "docs"),
)


class TestComputeAffectedPackages(unittest.TestCase):
    def test_leaf_change_affects_only_that_package(self) -> None:
        self.assertEqual(compute_affected_packages(WORKSPACE, ["apps/web/src/index.ts"]), ("web",))

    def test_change_propagates_to_transitive_dependents(self) -> None:
        self.assertEqual(
            compute_affected_packages(WORKSPACE, ["packages/utils/strings.py"]),
            ("api", "cli", "core", "utils", "web"),
        )

    def test_middle_change_does_not_affect_dependencies(self) -> None:
        self.assertEqual(
            compute_affected_packages(WORKSPACE, ["apps/api/server.py"]),
            ("api", "web"),
        )

    def test_multiple_changes_are_unioned(self) -> None:
        self.assertEqual(
            compute_affected_packages(WORKSPACE, ["docs/index.md", "apps/cli/main.py"]),
            ("cli", "docs"),
        )

    def test_no_changes_and_unowned_files_affect_nothing(self) -> None:
        self.assertEqual(compute_affected_packages(WORKSPACE, []), ())
        self.assertEqual(compute_affected_packages(WORKSPACE, ["README.md", "tools/x.sh"]), ())

    def test_prefix_without_separator_is_not_owned(self) -> None:
        self.assertEqual(compute_affected_packages(WORKSPACE, ["docs-old/page.md"]), ())

    def test_file_equal_to_package_path_is_owned(self) -> None:
        self.assertEqual(compute_affected_packages(WORKSPACE, ["docs"]), ("docs",))

    def test_paths_are_normalized(self) -> None:
        packages = [pkg("a", "./libs/a/"), pkg("b", "libs\\b", "a")]
        self.assertEqual(compute_affected_packages(packages, ["./libs//a/x.py"]), ("a", "b"))
        self.assertEqual(compute_affected_packages(packages, ["libs\\b\\y.py"]), ("b",))

    def test_deepest_nested_package_owns_file(self) -> None:
        packages = [pkg("outer", "libs"), pkg("inner", "libs/inner")]
        self.assertEqual(compute_affected_packages(packages, ["libs/inner/a.py"]), ("inner",))
        self.assertEqual(compute_affected_packages(packages, ["libs/other.py"]), ("outer",))

    def test_root_package_owns_unclaimed_files(self) -> None:
        packages = [pkg("root", ".", "lib"), pkg("lib", "lib")]
        self.assertEqual(compute_affected_packages(packages, ["setup.cfg"]), ("root",))
        self.assertEqual(compute_affected_packages(packages, ["lib/a.py"]), ("lib", "root"))

    def test_diamond_dependents_are_reported_once(self) -> None:
        packages = [pkg("base", "base"), pkg("l", "l", "base"), pkg("r", "r", "base"), pkg("top", "top", "l", "r")]
        self.assertEqual(compute_affected_packages(packages, ["base/a", "base/b"]), ("base", "l", "r", "top"))

    def test_result_is_independent_of_input_order(self) -> None:
        files = ["packages/core/a.py", "docs/b.md"]
        expected = compute_affected_packages(WORKSPACE, files)
        for order in itertools.permutations(WORKSPACE):
            self.assertEqual(compute_affected_packages(order, reversed(files)), expected)

    def test_accepts_generators(self) -> None:
        result = compute_affected_packages((p for p in WORKSPACE), (f for f in ["apps/api/x"]))
        self.assertEqual(result, ("api", "web"))

    def test_cycle_is_rejected(self) -> None:
        packages = [pkg("a", "a", "b"), pkg("b", "b", "a")]
        with self.assertRaises(DependencyCycleError):
            compute_affected_packages(packages, ["a/x.py"])


class TestTopologicalWaveOrder(unittest.TestCase):
    def test_waves_follow_dependency_depth(self) -> None:
        self.assertEqual(
            topological_wave_order(WORKSPACE),
            (("docs", "utils"), ("core",), ("api", "cli"), ("web",)),
        )

    def test_package_waits_for_its_deepest_dependency(self) -> None:
        packages = [pkg("a", "a"), pkg("b", "b", "a"), pkg("c", "c", "a", "b")]
        self.assertEqual(topological_wave_order(packages), (("a",), ("b",), ("c",)))

    def test_every_package_follows_its_dependencies(self) -> None:
        waves = topological_wave_order(WORKSPACE)
        wave_of = {name: index for index, wave in enumerate(waves) for name in wave}
        self.assertEqual(sorted(wave_of), sorted(p.name for p in WORKSPACE))
        for package in WORKSPACE:
            for dependency in package.dependencies:
                self.assertLess(wave_of[dependency], wave_of[package.name])

    def test_empty_workspace_has_no_waves(self) -> None:
        self.assertEqual(topological_wave_order([]), ())

    def test_independent_packages_share_one_sorted_wave(self) -> None:
        packages = [pkg("z", "z"), pkg("m", "m"), pkg("a", "a")]
        self.assertEqual(topological_wave_order(packages), (("a", "m", "z"),))

    def test_duplicate_dependency_entries_are_tolerated(self) -> None:
        packages = [pkg("a", "a"), pkg("b", "b", "a", "a")]
        self.assertEqual(topological_wave_order(packages), (("a",), ("b",)))

    def test_result_is_independent_of_input_order(self) -> None:
        expected = topological_wave_order(WORKSPACE)
        for order in itertools.permutations(WORKSPACE):
            self.assertEqual(topological_wave_order(order), expected)


class TestValidation(unittest.TestCase):
    def test_two_package_cycle_names_members(self) -> None:
        packages = [pkg("a", "a", "b"), pkg("b", "b", "a")]
        with self.assertRaises(DependencyCycleError) as caught:
            topological_wave_order(packages)
        self.assertEqual(caught.exception.cycle, ("a", "b", "a"))
        self.assertIn("a -> b -> a", str(caught.exception))

    def test_self_dependency_is_a_cycle(self) -> None:
        with self.assertRaises(DependencyCycleError) as caught:
            topological_wave_order([pkg("solo", "solo", "solo")])
        self.assertEqual(caught.exception.cycle, ("solo", "solo"))

    def test_cycle_behind_acyclic_prefix_reports_only_cycle(self) -> None:
        packages = [pkg("entry", "e", "x"), pkg("x", "x", "y"), pkg("y", "y", "z"), pkg("z", "z", "x")]
        with self.assertRaises(DependencyCycleError) as caught:
            topological_wave_order(packages)
        self.assertEqual(caught.exception.cycle, ("x", "y", "z", "x"))

    def test_cycle_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(DependencyCycleError, ValueError))

    def test_duplicate_name_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate package name 'a'"):
            topological_wave_order([pkg("a", "a"), pkg("a", "b")])

    def test_empty_name_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            topological_wave_order([pkg("", "a")])

    def test_unknown_dependency_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown package 'ghost'"):
            compute_affected_packages([pkg("a", "a", "ghost")], ["a/x"])

    def test_invalid_paths_are_rejected(self) -> None:
        for path in ("/abs/pkg", "../outside", "libs/../../x"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "invalid path"):
                topological_wave_order([pkg("a", path)])


if __name__ == "__main__":
    unittest.main()
