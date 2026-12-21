import json
import unittest

from repo_ready.ontology_utils_change_impact_analyzer import (
    ChangeImpactReport,
    analyze_change_impact,
)

# A small public repo layout: core <- storage <- api <- cli, plus an
# independent docs module and a private repo plugin depending on api.
SOURCES = {
    "core": ["src/core"],
    "storage": ["src/storage"],
    "api": ["src/api", "src/api/schema.py"],
    "api_schema": ["src/api/schema"],
    "cli": ["src/cli/main.py"],
    "docs": ["docs"],
    "plugin": ["plugins/private_repo"],
}
DEPENDENCIES = {
    "storage": ["core"],
    "api": ["storage", "core"],
    "api_schema": ["api"],
    "cli": ["api"],
    "plugin": ["api"],
    "docs": [],
}
TESTS = {
    "tests/test_core.py": ["core"],
    "tests/test_storage.py": ["storage"],
    "tests/test_api.py": ["api", "api_schema"],
    "tests/test_cli.py": ["cli"],
    "tests/test_docs.py": ["docs"],
    "tests/test_graded_plugin.py": ["plugin"],
}


def analyze(files, sources=SOURCES, dependencies=DEPENDENCIES, tests=TESTS):
    return analyze_change_impact(files, sources, dependencies, tests)


class TestTransitiveImpact(unittest.TestCase):
    def test_core_change_impacts_every_dependent(self) -> None:
        report = analyze(["src/core/model.py"])
        self.assertEqual(report.changed_modules, ("core",))
        self.assertEqual(
            report.impacted_modules, ("api", "api_schema", "cli", "core", "plugin", "storage")
        )
        self.assertEqual(
            report.distances,
            {"api": 1, "api_schema": 2, "cli": 2, "core": 0, "plugin": 2, "storage": 1},
        )
        self.assertNotIn("tests/test_docs.py", report.impacted_test_targets)
        self.assertEqual(len(report.impacted_test_targets), 5)

    def test_leaf_change_impacts_only_itself(self) -> None:
        report = analyze(["src/cli/main.py"])
        self.assertEqual(report.impacted_modules, ("cli",))
        self.assertEqual(report.transitive_modules, ())
        self.assertEqual(report.impacted_test_targets, ("tests/test_cli.py",))

    def test_transitive_modules_exclude_changed(self) -> None:
        report = analyze(["src/storage/db.py"])
        self.assertEqual(report.transitive_modules, ("api", "api_schema", "cli", "plugin"))

    def test_shortest_distance_wins(self) -> None:
        # api depends on core directly and through storage.
        report = analyze(["src/core/x.py"])
        self.assertEqual(report.distances["api"], 1)

    def test_multiple_changed_modules(self) -> None:
        report = analyze(["docs/index.md", "src/api/routes.py"])
        self.assertEqual(report.changed_modules, ("api", "docs"))
        self.assertEqual(report.impacted_modules, ("api", "api_schema", "cli", "docs", "plugin"))
        self.assertEqual(
            report.impacted_test_targets,
            (
                "tests/test_api.py",
                "tests/test_cli.py",
                "tests/test_docs.py",
                "tests/test_graded_plugin.py",
            ),
        )

    def test_cycle_terminates(self) -> None:
        deps = {"a": ["b"], "b": ["c"], "c": ["a"], "d": ["c"]}
        sources = {"a": ["a"], "b": ["b"], "c": ["c"], "d": ["d"]}
        report = analyze(["a/f.py"], sources, deps, {"t": ["d"]})
        self.assertEqual(report.distances, {"a": 0, "b": 2, "c": 1, "d": 2})
        self.assertEqual(report.impacted_test_targets, ("t",))

    def test_self_dependency_is_ignored(self) -> None:
        report = analyze(["m/f.py"], {"m": ["m"]}, {"m": ["m"]}, {})
        self.assertEqual(report.distances, {"m": 0})

    def test_dependency_only_module_can_be_covered(self) -> None:
        report = analyze(["x.py"], {"base": ["x.py"]}, {"top": ["base"]}, {"t": ["top"]})
        self.assertEqual(report.impacted_modules, ("base", "top"))
        self.assertEqual(report.impacted_test_targets, ("t",))


class TestFileOwnership(unittest.TestCase):
    def test_most_specific_owned_path_wins(self) -> None:
        self.assertEqual(analyze(["src/api/schema/v1.py"]).changed_modules, ("api_schema",))
        self.assertEqual(analyze(["src/api/schema.py"]).changed_modules, ("api",))
        self.assertEqual(analyze(["src/api/other.py"]).changed_modules, ("api",))

    def test_prefix_is_not_a_directory_match(self) -> None:
        report = analyze(["src/coreutils/x.py"])
        self.assertEqual(report.changed_modules, ())
        self.assertEqual(report.unmapped_files, ("src/coreutils/x.py",))

    def test_unmapped_files_are_reported(self) -> None:
        report = analyze(["README.md", "src/cli/main.py"])
        self.assertEqual(report.unmapped_files, ("README.md",))
        self.assertEqual(report.changed_modules, ("cli",))

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        report = analyze(["./src\\core//a.py", "src/core/a.py", " docs/ "])
        self.assertEqual(report.modified_files, ("docs", "src/core/a.py"))
        self.assertEqual(report.changed_modules, ("core", "docs"))

    def test_owned_paths_are_normalized(self) -> None:
        report = analyze(["lib/a.py"], {"lib": ["./lib/"]}, {}, {})
        self.assertEqual(report.changed_modules, ("lib",))


class TestDeterminism(unittest.TestCase):
    def test_input_order_does_not_matter(self) -> None:
        files = ["src/storage/a.py", "docs/x.md", "README.md"]
        first = analyze(files)
        second = analyze(
            list(reversed(files)),
            dict(reversed(list(SOURCES.items()))),
            {k: list(reversed(v)) for k, v in reversed(list(DEPENDENCIES.items()))},
            dict(reversed(list(TESTS.items()))),
        )
        self.assertEqual(first, second)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(hash(first), hash(second))

    def test_to_dict_is_json_ready(self) -> None:
        report = analyze(["src/storage/a.py", "README.md"])
        payload = report.to_dict()
        self.assertEqual(json.loads(json.dumps(payload)), payload)
        self.assertEqual(payload["changed_modules"], ["storage"])
        self.assertEqual(payload["unmapped_files"], ["README.md"])
        self.assertEqual(list(payload["distances"]), payload["impacted_modules"])

    def test_empty_change_set(self) -> None:
        report = analyze([])
        self.assertIsInstance(report, ChangeImpactReport)
        self.assertFalse(report.has_impact)
        self.assertEqual(report.impacted_test_targets, ())
        self.assertEqual(report.distances, {})

    def test_accepts_generators(self) -> None:
        report = analyze(path for path in ["src/cli/main.py"])
        self.assertTrue(report.has_impact)


class TestInvalidInput(unittest.TestCase):
    def test_bare_string_file_list(self) -> None:
        with self.assertRaises(TypeError):
            analyze("src/core/a.py")

    def test_non_iterable_file_list(self) -> None:
        with self.assertRaises(TypeError):
            analyze(42)

    def test_non_string_path(self) -> None:
        with self.assertRaises(TypeError):
            analyze([None])

    def test_blank_paths(self) -> None:
        for path in ["", "   ", "./", "."]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                analyze([path])

    def test_unsafe_paths(self) -> None:
        for path in ["/etc/passwd", "C:/repo/a.py", "src/../a.py", "..\\a.py"]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                analyze([path])

    def test_non_mapping_arguments(self) -> None:
        with self.assertRaises(TypeError):
            analyze([], sources=[("core", ["src/core"])])
        with self.assertRaises(TypeError):
            analyze([], dependencies=["core"])
        with self.assertRaises(TypeError):
            analyze([], tests="tests")

    def test_bare_string_entries(self) -> None:
        with self.assertRaises(TypeError):
            analyze([], sources={"core": "src/core"})
        with self.assertRaises(TypeError):
            analyze([], dependencies={"api": "core"})
        with self.assertRaises(TypeError):
            analyze([], tests={"t": "core"})

    def test_invalid_names(self) -> None:
        with self.assertRaises(TypeError):
            analyze([], sources={1: ["a"]})
        with self.assertRaises(ValueError):
            analyze([], dependencies={" ": []})
        with self.assertRaises(TypeError):
            analyze([], dependencies={"a": [None]})
        with self.assertRaises(ValueError):
            analyze([], tests={"": ["core"]})

    def test_ambiguous_ownership(self) -> None:
        with self.assertRaises(ValueError):
            analyze([], sources={"a": ["lib"], "b": ["./lib/"]}, dependencies={}, tests={})

    def test_duplicate_ownership_by_same_module_is_fine(self) -> None:
        report = analyze(["lib/x"], {"a": ["lib", "lib/"]}, {}, {})
        self.assertEqual(report.changed_modules, ("a",))

    def test_unknown_test_module(self) -> None:
        with self.assertRaises(ValueError):
            analyze([], tests={"t": ["missing"]})

    def test_error_messages_do_not_echo_values(self) -> None:
        secret = "hunter2"
        with self.assertRaises(ValueError) as caught:
            analyze([f"/{secret}"])
        self.assertNotIn(secret, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
