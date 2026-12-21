import json
import unittest

from repo_ready.module_cohesion_metrics import (
    DEFAULT_MIN_FAN_IN,
    DEFAULT_MIN_FAN_OUT,
    DEFAULT_TOP_N,
    CohesionReport,
    ModuleMetrics,
    PackageMetrics,
    analyze_module_cohesion,
    find_coupling_hubs,
    rank_coupling_hubs,
)

REPORT_KEYS = {"edges", "external_dependencies", "modules", "packages", "hubs"}
MODULE_KEYS = {"module", "fan_in", "fan_out", "instability", "hub_score"}
PACKAGE_KEYS = {"package", "modules", "fan_in", "fan_out", "instability", "hub_score"}


def coupling_sample() -> dict[str, list[str]]:
    """Return a dependency graph with one clear hub, ``app.util``.

    ``app.util`` has four dependents and three dependencies (fan-in 4,
    fan-out 3, instability 3/7, hub score 12).  ``app.api`` has three of
    each, and ``app.core`` is the stable foundation that everything relies
    on.  ``json``, ``os`` and ``sqlite3`` are external modules that appear in
    dependency lists but are not keys of the graph.
    """
    return {
        "app.api": ["app.core", "app.db", "app.util"],
        "app.bus": ["app.api", "app.core", "app.db", "app.util"],
        "app.cli": ["app.core", "app.db", "app.util"],
        "app.core": [],
        "app.db": ["app.core", "sqlite3"],
        "app.test": ["app.api", "app.bus", "app.core", "app.web"],
        "app.util": ["app.core", "json", "os"],
        "app.web": ["app.api", "app.core", "app.util"],
    }


def cohesion_record(module: str, fan_in: int, fan_out: int) -> ModuleMetrics:
    """Build a ``ModuleMetrics`` record with a matching hub score."""
    return ModuleMetrics(
        module=module,
        fan_in=fan_in,
        fan_out=fan_out,
        instability=0.0,
        hub_score=fan_in * fan_out,
    )


class TestModuleTable(unittest.TestCase):
    def test_full_module_table(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        self.assertEqual(
            cohesion.modules,
            (
                ModuleMetrics("app.api", 3, 3, 0.5, 9),
                ModuleMetrics("app.bus", 1, 4, 0.8, 4),
                ModuleMetrics("app.cli", 0, 3, 1.0, 0),
                ModuleMetrics("app.core", 7, 0, 0.0, 0),
                ModuleMetrics("app.db", 3, 2, 0.4, 6),
                ModuleMetrics("app.test", 0, 4, 1.0, 0),
                ModuleMetrics("app.util", 4, 3, 3 / 7, 12),
                ModuleMetrics("app.web", 1, 3, 0.75, 3),
            ),
        )

    def test_module_table_is_ordered_by_name(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        self.assertEqual([record.module for record in cohesion.modules], sorted(coupling_sample()))

    def test_fan_in_counts_distinct_dependents_only(self) -> None:
        cohesion = analyze_module_cohesion(
            {
                "app.core": [],
                "app.a": ["app.core"],
                "app.b": ["app.core", "app.core"],
                "app.c": ["app.core"],
            }
        )

        self.assertEqual(cohesion.module("app.core"), ModuleMetrics("app.core", 3, 0, 0.0, 0))
        self.assertEqual(cohesion.edges, 3)
        self.assertEqual(cohesion.external_dependencies, ())

    def test_stable_foundation_has_zero_instability(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        foundation = cohesion.module("app.core")
        self.assertEqual((foundation.fan_in, foundation.fan_out, foundation.instability), (7, 0, 0.0))
        self.assertEqual(foundation.hub_score, 0)

    def test_leaf_depending_on_everything_has_instability_one(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        leaf = cohesion.module("app.cli")
        self.assertEqual((leaf.fan_in, leaf.fan_out, leaf.instability), (0, 3, 1.0))
        self.assertEqual(leaf.hub_score, 0)

    def test_isolated_module_has_zero_instability_and_score(self) -> None:
        cohesion = analyze_module_cohesion({"lonely": []})

        self.assertEqual(cohesion.module("lonely"), ModuleMetrics("lonely", 0, 0, 0.0, 0))
        self.assertEqual(cohesion.hubs, ())
        self.assertEqual(cohesion.edges, 0)
        self.assertEqual(cohesion.external_dependencies, ())

    def test_empty_graph_is_a_valid_empty_report(self) -> None:
        cohesion = analyze_module_cohesion({})

        self.assertEqual(cohesion, CohesionReport((), (), (), 0, ()))
        self.assertEqual(
            cohesion.to_dict(),
            {"edges": 0, "external_dependencies": [], "modules": [], "packages": [], "hubs": []},
        )
        self.assertEqual(find_coupling_hubs(cohesion), ())

    def test_mutual_dependencies_count_on_both_sides(self) -> None:
        cohesion = analyze_module_cohesion({"a": ["b"], "b": ["a"]})

        self.assertEqual(cohesion.module("a"), ModuleMetrics("a", 1, 1, 0.5, 1))
        self.assertEqual(cohesion.module("b"), ModuleMetrics("b", 1, 1, 0.5, 1))
        self.assertEqual(cohesion.edges, 2)

    def test_instability_is_fan_out_over_total_coupling(self) -> None:
        cohesion = analyze_module_cohesion(
            {
                "hub": ["d1", "d2", "d3"],
                "d1": [],
                "d2": [],
                "d3": [],
                "u1": ["hub"],
                "u2": ["hub"],
            }
        )

        hub = cohesion.module("hub")
        self.assertEqual((hub.fan_in, hub.fan_out), (2, 3))
        self.assertAlmostEqual(hub.instability, 3 / 5)
        self.assertEqual(hub.hub_score, 6)

    def test_instability_stays_between_zero_and_one(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        for record in cohesion.modules:
            self.assertGreaterEqual(record.instability, 0.0)
            self.assertLessEqual(record.instability, 1.0)

    def test_lookup_returns_the_metrics_record(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        self.assertEqual(cohesion.module("app.util").hub_score, 12)
        with self.assertRaises(KeyError):
            cohesion.module("app.missing")
        with self.assertRaises(KeyError):
            cohesion.package("nowhere")

    def test_public_defaults(self) -> None:
        self.assertEqual((DEFAULT_MIN_FAN_IN, DEFAULT_MIN_FAN_OUT, DEFAULT_TOP_N), (3, 3, 10))


class TestCohesionHubRanking(unittest.TestCase):
    def test_default_thresholds_select_the_sample_hubs(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        self.assertEqual([hub.module for hub in cohesion.hubs], ["app.util", "app.api"])
        self.assertEqual([hub.hub_score for hub in cohesion.hubs], [12, 9])

    def test_hubs_are_ordered_by_score_then_fan_in_then_name(self) -> None:
        cohesion = analyze_module_cohesion(
            {
                "hub.a": ["x1", "x2", "x3"],
                "hub.b": ["y1", "y2", "y3"],
                "hub.c": ["z1", "z2", "z3"],
                "x1": [],
                "x2": [],
                "x3": [],
                "y1": [],
                "y2": [],
                "y3": [],
                "z1": [],
                "z2": [],
                "z3": [],
                "u1": ["hub.a", "hub.b", "hub.c"],
                "u2": ["hub.a", "hub.b", "hub.c"],
                "u3": ["hub.a", "hub.b", "hub.c"],
                "u4": ["hub.b", "hub.c"],
                "u5": ["hub.c"],
            }
        )

        # hub.c has fan-in 5, hub.b fan-in 4 and hub.a fan-in 3, all with
        # fan-out 3, so their scores (15, 12, 9) already order them.
        self.assertEqual(
            [(hub.module, hub.fan_in, hub.fan_out, hub.hub_score) for hub in cohesion.hubs],
            [("hub.c", 5, 3, 15), ("hub.b", 4, 3, 12), ("hub.a", 3, 3, 9)],
        )
        self.assertEqual([hub.module for hub in cohesion.hubs], ["hub.c", "hub.b", "hub.a"])

    def test_equal_score_breaks_on_fan_in(self) -> None:
        # Four callers depend on wide and tall (fan-in 4 each); tight is
        # depended on by only two.  With fan-out 4, 4 and 8 respectively,
        # every hub scores 16, so the ranking falls back to fan-in: wide and
        # tall tie and break on name, and tight (fan-in 2) comes last.
        dependencies: dict[str, list[str]] = {
            "wide": ["w1", "w2", "w3", "w4"],
            "tall": ["t1", "t2", "t3", "t4"],
            "tight": ["g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8"],
        }
        for name in (
            "w1", "w2", "w3", "w4",
            "t1", "t2", "t3", "t4",
            "g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8",
        ):
            dependencies[name] = []
        for name in ("u1", "u2", "u3", "u4"):
            dependencies[name] = ["wide", "tall"]
        for name in ("c1", "c2"):
            dependencies[name] = ["tight"]
        cohesion = analyze_module_cohesion(dependencies, min_fan_in=2, min_fan_out=4)

        self.assertEqual(
            [(hub.module, hub.fan_in, hub.fan_out, hub.hub_score) for hub in cohesion.hubs],
            [("tall", 4, 4, 16), ("wide", 4, 4, 16), ("tight", 2, 8, 16)],
        )

    def test_equal_score_and_fan_in_breaks_on_name(self) -> None:
        cohesion = analyze_module_cohesion(
            {
                "hub.z": ["x1", "x2", "x3"],
                "hub.a": ["y1", "y2", "y3"],
                "x1": [],
                "x2": [],
                "x3": [],
                "y1": [],
                "y2": [],
                "y3": [],
                "u1": ["hub.z", "hub.a"],
                "u2": ["hub.z", "hub.a"],
                "u3": ["hub.z", "hub.a"],
            }
        )

        self.assertEqual([hub.module for hub in cohesion.hubs], ["hub.a", "hub.z"])

    def test_thresholds_are_configurable(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        relaxed = find_coupling_hubs(cohesion, min_fan_in=1, min_fan_out=1)

        self.assertEqual(
            [hub.module for hub in relaxed],
            ["app.util", "app.api", "app.db", "app.bus", "app.web"],
        )
        self.assertEqual(find_coupling_hubs(cohesion, min_fan_in=100), ())
        self.assertEqual(find_coupling_hubs(cohesion, min_fan_out=100), ())

    def test_thresholds_used_for_the_report_are_the_default_lookup(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample(), min_fan_in=1, min_fan_out=1)

        self.assertEqual(find_coupling_hubs(cohesion), cohesion.hubs)
        self.assertEqual(
            [hub.module for hub in find_coupling_hubs(cohesion)],
            ["app.util", "app.api", "app.db", "app.bus", "app.web"],
        )
        self.assertEqual((cohesion.min_fan_in, cohesion.min_fan_out), (1, 1))

    def test_one_threshold_can_be_lowered_independently(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        consumers = find_coupling_hubs(cohesion, min_fan_in=1, min_fan_out=1)
        self.assertEqual(
            [hub.module for hub in consumers],
            ["app.util", "app.api", "app.db", "app.bus", "app.web"],
        )
        # app.core has seven dependents but no dependencies, so it stays out
        # of the hub ranking at every threshold.
        self.assertNotIn("app.core", [hub.module for hub in consumers])
        self.assertEqual(find_coupling_hubs(cohesion, min_fan_in=5, min_fan_out=1), ())

    def test_a_hub_needs_both_directions_of_coupling(self) -> None:
        cohesion = analyze_module_cohesion(
            {
                "hub": ["d1", "d2", "d3"],
                "d1": ["hub"],
                "d2": ["hub"],
                "d3": ["hub"],
                "d4": ["hub"],
            }
        )

        hub_metrics = cohesion.module("hub")
        self.assertEqual((hub_metrics.fan_in, hub_metrics.fan_out), (4, 3))
        self.assertEqual([hub.module for hub in cohesion.hubs], ["hub"])
        # d1, d2 and d3 depend on hub and are depended on only by hub.
        self.assertEqual(cohesion.module("d1"), ModuleMetrics("d1", 1, 1, 0.5, 1))
        # d4 depends on hub without being depended on.
        self.assertEqual(cohesion.module("d4"), ModuleMetrics("d4", 0, 1, 1.0, 0))
        self.assertEqual(
            [hub.module for hub in find_coupling_hubs(cohesion, min_fan_in=1, min_fan_out=2)],
            ["hub"],
        )
        self.assertEqual(
            [hub.module for hub in find_coupling_hubs(cohesion, min_fan_in=1, min_fan_out=1)],
            ["hub", "d1", "d2", "d3"],
        )

    def test_find_coupling_hubs_rejects_non_report_values(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        for bad in (cohesion.modules, None, {}, [], "report"):
            with self.subTest(report=bad), self.assertRaises(TypeError):
                find_coupling_hubs(bad)  # type: ignore[arg-type]

    def test_hub_names_are_unique(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        hubs = find_coupling_hubs(cohesion, min_fan_in=1, min_fan_out=1)

        self.assertEqual(len({hub.module for hub in hubs}), len(hubs))

    def test_rank_coupling_hubs_accepts_any_records_and_deduplicates(self) -> None:
        records = [
            cohesion_record("app.util", 1, 1),
            cohesion_record("app.util", 4, 3),
            cohesion_record("app.api", 3, 3),
            cohesion_record("app.core", 9, 0),
        ]

        ranked = rank_coupling_hubs(records, min_fan_in=1, min_fan_out=1)

        self.assertEqual([(hub.module, hub.fan_in) for hub in ranked], [("app.util", 4), ("app.api", 3)])
        self.assertEqual(rank_coupling_hubs(records, min_fan_in=1, min_fan_out=1), ranked)

    def test_rank_coupling_hubs_rejects_non_records(self) -> None:
        with self.assertRaises(TypeError):
            rank_coupling_hubs([{"module": "app.util", "fan_in": 4, "fan_out": 3}])  # type: ignore[list-item]


class TestPackageRollup(unittest.TestCase):
    def test_packages_are_derived_from_dotted_names(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        self.assertEqual(
            [package.package for package in cohesion.packages],
            [
                "app",
                "app.api",
                "app.bus",
                "app.cli",
                "app.core",
                "app.db",
                "app.test",
                "app.util",
                "app.web",
            ],
        )
        top_level = cohesion.package("app")
        self.assertEqual(top_level.modules, tuple(sorted(coupling_sample())))
        self.assertEqual(top_level.fan_in, 0)
        self.assertEqual(top_level.fan_out, 3)
        self.assertEqual(top_level.instability, 1.0)
        self.assertEqual(top_level.hub_score, 0)

    def test_single_module_package_repeats_the_module_metrics(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        self.assertEqual(
            cohesion.package("app.util"),
            PackageMetrics(
                package="app.util",
                modules=("app.util",),
                fan_in=4,
                fan_out=3,
                instability=3 / 7,
                hub_score=12,
            ),
        )

    def test_internal_coupling_is_left_out_of_package_counts(self) -> None:
        cohesion = analyze_module_cohesion(
            {
                "app.a": ["app.b", "ext"],
                "app.b": ["app.a", "ext"],
                "app.c": [],
                "cli": ["app.a", "app.b"],
            }
        )

        package = cohesion.package("app")
        self.assertEqual(package.modules, ("app.a", "app.b", "app.c"))
        self.assertEqual((package.fan_in, package.fan_out, package.instability, package.hub_score), (1, 1, 0.5, 1))

    def test_nested_packages_roll_up_children(self) -> None:
        cohesion = analyze_module_cohesion(
            {
                "pkg.sub.one": ["pkg.sub.two", "pkg.sub.three"],
                "pkg.sub.two": [],
                "pkg.sub.three": [],
                "pkg.use": ["pkg.sub.one"],
            }
        )

        nested = cohesion.package("pkg.sub")
        self.assertEqual(nested.modules, ("pkg.sub.one", "pkg.sub.three", "pkg.sub.two"))
        self.assertEqual((nested.fan_in, nested.fan_out), (1, 0))
        outer = cohesion.package("pkg")
        self.assertEqual(outer.modules, nested.modules + ("pkg.use",))
        self.assertEqual((outer.fan_in, outer.fan_out), (0, 0))

    def test_explicit_packages_add_extra_members(self) -> None:
        cohesion = analyze_module_cohesion(
            {"core": [], "helper": [], "app.main": ["core"], "tool": ["helper"]},
            packages={"shared": ["core", "helper"]},
        )

        shared = cohesion.package("shared")
        self.assertEqual(shared.modules, ("core", "helper"))
        self.assertEqual(shared.fan_in, 2)
        self.assertEqual(shared.fan_out, 0)

    def test_explicit_package_with_no_members_is_still_reported(self) -> None:
        cohesion = analyze_module_cohesion({"a": []}, packages={"empty-ish": []})

        self.assertEqual(cohesion.package("empty-ish"), PackageMetrics("empty-ish", (), 0, 0, 0.0, 0))
        self.assertEqual([package.package for package in cohesion.packages], ["a", "empty-ish"])

    def test_explicit_package_members_are_deduplicated(self) -> None:
        cohesion = analyze_module_cohesion(
            {"core": ["ext"], "helper": [], "user": ["core"]},
            packages={"shared": ["core", "core", " core "]},
        )

        self.assertEqual(cohesion.package("shared").modules, ("core",))
        self.assertEqual(cohesion.package("shared").fan_in, 1)
        self.assertEqual(cohesion.package("shared").fan_out, 1)
        with self.assertRaises(ValueError):
            analyze_module_cohesion({"core": []}, packages={"shared": ["core", "missing"]})

    def test_package_lookup_raises_for_unknown_packages(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        with self.assertRaises(KeyError):
            cohesion.package("app.missing")


class TestDeterminismAndOrdering(unittest.TestCase):
    def test_results_do_not_depend_on_input_order(self) -> None:
        dependencies = coupling_sample()
        reversed_dependencies = dict(reversed(dependencies.items()))
        shuffled_targets = {name: list(reversed(targets)) for name, targets in reversed_dependencies.items()}

        first = analyze_module_cohesion(dependencies)
        second = analyze_module_cohesion(reversed_dependencies)
        third = analyze_module_cohesion(shuffled_targets)

        self.assertEqual(first, second)
        self.assertEqual(first, third)
        self.assertEqual(first.to_dict(), third.to_dict())

    def test_repeated_analysis_is_identical(self) -> None:
        dependencies = coupling_sample()

        self.assertEqual(analyze_module_cohesion(dependencies), analyze_module_cohesion(dependencies))

    def test_json_round_trip_is_stable(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        document = cohesion.to_dict()
        text = json.dumps(document, sort_keys=True)
        self.assertEqual(json.loads(text), document)
        self.assertEqual(json.dumps(document, sort_keys=True), text)
        self.assertEqual(set(document), REPORT_KEYS)

    def test_module_to_dict_has_the_documented_keys(self) -> None:
        record = analyze_module_cohesion(coupling_sample()).module("app.util")

        self.assertEqual(set(record.to_dict()), MODULE_KEYS)
        self.assertEqual(
            record.to_dict(),
            {"module": "app.util", "fan_in": 4, "fan_out": 3, "instability": 3 / 7, "hub_score": 12},
        )

    def test_package_to_dict_has_the_documented_keys(self) -> None:
        package = analyze_module_cohesion(coupling_sample()).package("app")

        self.assertEqual(set(package.to_dict()), PACKAGE_KEYS)
        self.assertEqual(package.to_dict()["modules"], sorted(coupling_sample()))
        self.assertEqual(package.to_dict()["package"], "app")

    def test_to_dict_limit_truncates_hubs_only(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        limited = cohesion.to_dict(limit=1)

        self.assertEqual([hub["module"] for hub in limited["hubs"]], ["app.util"])
        self.assertEqual(len(limited["modules"]), len(cohesion.modules))
        self.assertEqual(len(limited["packages"]), len(cohesion.packages))
        self.assertEqual(limited["hubs"], [cohesion.hubs[0].to_dict()])
        self.assertEqual(cohesion.to_dict(limit=0)["hubs"], [])
        self.assertEqual(cohesion.to_dict(limit=10)["hubs"], cohesion.to_dict()["hubs"])

    def test_to_dict_limit_rejects_invalid_values(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())

        for bad in (-1, True, 1.5, "2"):
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                cohesion.to_dict(limit=bad)  # type: ignore[arg-type]

    def test_to_dict_does_not_expose_internal_sets(self) -> None:
        document = analyze_module_cohesion(coupling_sample()).to_dict()

        self.assertIsInstance(document["external_dependencies"], list)
        self.assertIsInstance(document["modules"], list)
        self.assertIsInstance(document["packages"], list)
        self.assertIsInstance(document["hubs"], list)
        self.assertEqual(json.loads(json.dumps(document)), document)


class TestNameNormalization(unittest.TestCase):
    def test_names_and_targets_are_stripped_and_duplicates_removed(self) -> None:
        cohesion = analyze_module_cohesion(
            {
                " app.core ": [" app.util ", "app.util"],
                "app.util": (),
                "\tapp.use\n": ["app.core"],
            }
        )

        self.assertEqual([record.module for record in cohesion.modules], ["app.core", "app.use", "app.util"])
        self.assertEqual(cohesion.module("app.core"), ModuleMetrics("app.core", 1, 1, 0.5, 1))
        self.assertEqual(cohesion.module("app.use"), ModuleMetrics("app.use", 0, 1, 1.0, 0))
        self.assertEqual(cohesion.module("app.util"), ModuleMetrics("app.util", 1, 0, 0.0, 0))
        self.assertEqual(cohesion.edges, 2)
        self.assertEqual(cohesion.external_dependencies, ())

    def test_duplicate_module_name_after_stripping_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            analyze_module_cohesion({"app": [], " app ": []})

    def test_self_dependency_is_ignored(self) -> None:
        cohesion = analyze_module_cohesion({"app.a": ["app.a", "app.b"], "app.b": ["app.a"]})

        self.assertEqual(cohesion.module("app.a"), ModuleMetrics("app.a", 1, 1, 0.5, 1))
        self.assertEqual(cohesion.module("app.b"), ModuleMetrics("app.b", 1, 1, 0.5, 1))
        self.assertEqual(cohesion.edges, 2)
        self.assertEqual(cohesion.external_dependencies, ())

    def test_external_dependencies_count_toward_fan_out(self) -> None:
        cohesion = analyze_module_cohesion({"app.a": ["os", "json", "os"], "app.b": ["json"]})

        self.assertEqual(cohesion.module("app.a"), ModuleMetrics("app.a", 0, 2, 1.0, 0))
        self.assertEqual(cohesion.external_dependencies, ("json", "os"))
        self.assertEqual(cohesion.edges, 3)
        self.assertEqual([record.module for record in cohesion.modules], ["app.a", "app.b"])

    def test_external_names_are_not_modules_in_the_report(self) -> None:
        cohesion = analyze_module_cohesion({"app.a": ["os"], "app.b": []})

        self.assertEqual(cohesion.module("app.a").fan_out, 1)
        self.assertEqual(cohesion.module("app.b").fan_in, 0)
        self.assertEqual(cohesion.module("app.b").fan_out, 0)
        self.assertNotIn("os", [record.module for record in cohesion.modules])
        with self.assertRaises(KeyError):
            cohesion.module("os")

    def test_generators_and_sets_are_accepted_as_dependency_lists(self) -> None:
        cohesion = analyze_module_cohesion(
            {
                "app.a": (name for name in ["app.b", "app.c", "app.b"]),
                "app.b": {"app.c"},
                "app.c": iter(()),
            }
        )

        self.assertEqual(cohesion.module("app.a"), ModuleMetrics("app.a", 0, 2, 1.0, 0))
        self.assertEqual(cohesion.module("app.b"), ModuleMetrics("app.b", 1, 1, 0.5, 1))
        self.assertEqual(cohesion.module("app.c"), ModuleMetrics("app.c", 2, 0, 0.0, 0))
        self.assertEqual(cohesion.edges, 3)

    def test_empty_graph_with_explicit_empty_package(self) -> None:
        cohesion = analyze_module_cohesion({}, packages={"pkg": []})

        self.assertEqual(cohesion.modules, ())
        self.assertEqual(cohesion.packages, (PackageMetrics("pkg", (), 0, 0, 0.0, 0),))

    def test_analysis_does_not_mutate_its_inputs(self) -> None:
        dependencies = coupling_sample()
        snapshot = {name: list(targets) for name, targets in dependencies.items()}

        analyze_module_cohesion(dependencies, packages={"shared": ["app.core"]})

        self.assertEqual(dependencies, snapshot)


class TestModuleCohesionRejectedInputs(unittest.TestCase):
    def test_dependencies_must_be_a_mapping(self) -> None:
        for bad in (None, [], ["app"], "app", 3):
            with self.subTest(dependencies=bad), self.assertRaises(TypeError):
                analyze_module_cohesion(bad)  # type: ignore[arg-type]

    def test_dependency_lists_must_be_non_string_iterables(self) -> None:
        for bad in ("app.b", b"app.b", 3, None):
            with self.subTest(targets=bad), self.assertRaises(TypeError):
                analyze_module_cohesion({"app.a": bad})  # type: ignore[dict-item]

    def test_dependency_names_must_be_non_blank_strings(self) -> None:
        for bad in ("", "   ", "\t\n"):
            with self.subTest(target=bad), self.assertRaises(ValueError):
                analyze_module_cohesion({"app.a": [bad]})
        for bad in (None, 3, b"app.b"):
            with self.subTest(target=bad), self.assertRaises(TypeError):
                analyze_module_cohesion({"app.a": [bad]})  # type: ignore[list-item]

    def test_module_names_must_be_non_blank_strings(self) -> None:
        for bad in ("", "  ", "\t\n"):
            with self.subTest(name=bad), self.assertRaises(ValueError):
                analyze_module_cohesion({bad: []})
        for bad in (None, 3, b"app"):
            with self.subTest(name=bad), self.assertRaises(TypeError):
                analyze_module_cohesion({bad: []})  # type: ignore[dict-item]

    def test_packages_must_be_a_mapping_when_given(self) -> None:
        for bad in ([], "app", 3):
            with self.subTest(packages=bad), self.assertRaises(TypeError):
                analyze_module_cohesion({"app.a": []}, packages=bad)  # type: ignore[arg-type]

    def test_package_names_must_be_non_blank_strings(self) -> None:
        with self.assertRaises(ValueError):
            analyze_module_cohesion({"app.a": []}, packages={" ": ["app.a"]})
        with self.assertRaises(TypeError):
            analyze_module_cohesion({"app.a": []}, packages={None: ["app.a"]})  # type: ignore[dict-item]

    def test_package_members_must_be_a_non_string_iterable(self) -> None:
        for bad in ("app.a", b"app.a", 3, None):
            with self.subTest(members=bad), self.assertRaises(TypeError):
                analyze_module_cohesion({"app.a": []}, packages={"pkg": bad})  # type: ignore[dict-item]

    def test_package_members_must_name_analysed_modules(self) -> None:
        with self.assertRaises(ValueError):
            analyze_module_cohesion({"app.a": []}, packages={"pkg": ["app.missing"]})

    def test_package_cannot_list_itself_as_a_member(self) -> None:
        with self.assertRaises(ValueError):
            analyze_module_cohesion({"pkg": []}, packages={"pkg": ["pkg"]})

    def test_package_members_must_be_non_blank_strings(self) -> None:
        with self.assertRaises(ValueError):
            analyze_module_cohesion({"app.a": []}, packages={"pkg": ["  "]})
        with self.assertRaises(TypeError):
            analyze_module_cohesion({"app.a": []}, packages={"pkg": [3]})  # type: ignore[list-item]

    def test_thresholds_must_be_positive_integers(self) -> None:
        cohesion = analyze_module_cohesion(coupling_sample())
        for field in ("min_fan_in", "min_fan_out"):
            for bad in (0, -1, 1.5, "3", True):
                with self.subTest(field=field, value=bad), self.assertRaises(ValueError):
                    analyze_module_cohesion(coupling_sample(), **{field: bad})  # type: ignore[arg-type]
            for bad in (0, -1, 1.5, "3", True):
                with self.subTest(field=field, value=bad), self.assertRaises(ValueError):
                    find_coupling_hubs(cohesion, **{field: bad})  # type: ignore[arg-type]
            for bad in (0, -1, 1.5, "3", True):
                with self.subTest(field=field, value=bad), self.assertRaises(ValueError):
                    rank_coupling_hubs(cohesion.modules, **{field: bad})  # type: ignore[arg-type]

    def test_non_integer_threshold_of_none_is_a_value_error(self) -> None:
        # None means "use the report's threshold" for find_coupling_hubs only.
        cohesion = analyze_module_cohesion(coupling_sample(), min_fan_in=1, min_fan_out=1)
        self.assertEqual(find_coupling_hubs(cohesion, min_fan_in=None), cohesion.hubs)
        with self.assertRaises(ValueError):
            analyze_module_cohesion(coupling_sample(), min_fan_in=None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            analyze_module_cohesion(coupling_sample(), min_fan_out=None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            rank_coupling_hubs(cohesion.modules, min_fan_in=None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            rank_coupling_hubs(cohesion.modules, min_fan_out=None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
