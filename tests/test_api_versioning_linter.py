import json
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.api_versioning_linter import (
    DEFAULT_METHOD,
    HTTP_METHODS,
    RULES,
    SEVERITIES,
    RouteSpec,
    VersionLintFinding,
    VersionLintReport,
    lint_api_versions,
)

REPORT_KEYS = {
    "routes_checked",
    "versions",
    "latest_version",
    "deprecated_versions",
    "total_findings",
    "rule_totals",
    "severity_totals",
    "clean",
    "ok",
    "findings",
}
FINDING_KEYS = {
    "rule",
    "severity",
    "method",
    "path",
    "version",
    "latest_version",
    "message",
    "route",
}


def lint(routes, **kwargs) -> VersionLintReport:
    return lint_api_versions(routes, **kwargs)


def triples(report: VersionLintReport) -> list[tuple[str, str, str]]:
    return [(f.rule, f.severity, f.route) for f in report.findings]


def rules(report: VersionLintReport) -> list[str]:
    return [f.rule for f in report.findings]


def paths(report: VersionLintReport) -> list[str]:
    return [f.path for f in report.findings]


class TestConstants(unittest.TestCase):
    def test_rule_identifiers_are_unique_and_reportable(self) -> None:
        self.assertEqual(len(RULES), len(set(RULES)))
        self.assertIn("mixed_version_prefixes", RULES)
        self.assertIn("deprecated_version_reference", RULES)
        self.assertIn("method_removed", RULES)
        self.assertIn("path_parameter_renamed", RULES)
        self.assertEqual(set(SEVERITIES), {"error", "warning", "info"})
        self.assertEqual(len(SEVERITIES), len(set(SEVERITIES)))

    def test_http_methods_and_default(self) -> None:
        self.assertIn(DEFAULT_METHOD, HTTP_METHODS)
        self.assertEqual(len(HTTP_METHODS), len(set(HTTP_METHODS)))
        self.assertTrue(all(method == method.upper() for method in HTTP_METHODS))


class TestRouteSpec(unittest.TestCase):
    def test_defaults(self) -> None:
        route = RouteSpec("/v1/users")
        self.assertEqual(route.path, "/v1/users")
        self.assertEqual(route.method, "GET")
        self.assertFalse(route.deprecated)

    def test_is_frozen(self) -> None:
        route = RouteSpec("/v1/users", "post", True)
        with self.assertRaises(FrozenInstanceError):
            route.path = "/v2/users"  # type: ignore[misc]

    def test_equality_is_by_value(self) -> None:
        self.assertEqual(RouteSpec("/v1/users"), RouteSpec("/v1/users", "GET", False))
        self.assertNotEqual(RouteSpec("/v1/users"), RouteSpec("/v2/users"))


class TestCleanInventories(unittest.TestCase):
    def test_empty_inventory_is_clean(self) -> None:
        report = lint([])
        self.assertEqual(report.findings, ())
        self.assertEqual(report.routes_checked, 0)
        self.assertEqual(report.versions, ())
        self.assertIsNone(report.latest_version)
        self.assertEqual(report.deprecated_versions, ())
        self.assertTrue(report.clean)
        self.assertTrue(report.ok)

    def test_single_version_happy_path(self) -> None:
        routes = [
            RouteSpec("/v2/users"),
            RouteSpec("/v2/users/{id}", "get"),
            RouteSpec("/api/v2/users/{id}/orders", "POST"),
            {"path": "/v2/orders", "method": "delete"},
        ]
        report = lint(routes)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.clean)
        self.assertEqual(report.routes_checked, 4)
        self.assertEqual(report.versions, ("2",))
        self.assertEqual(report.latest_version, "2")
        self.assertEqual(report.total_findings, 0)
        self.assertEqual(report.rule_totals, {rule: 0 for rule in RULES})
        self.assertEqual(report.severity_totals, {severity: 0 for severity in SEVERITIES})

    def test_route_forms_are_equivalent(self) -> None:
        from_specs = lint([RouteSpec("/v2/users"), RouteSpec("/v2/orders", "POST")])
        from_mappings = lint(
            [{"path": "/v2/users"}, {"path": "/v2/orders", "method": "post"}]
        )
        from_strings = lint(["/v2/users", RouteSpec("/v2/orders", "POST")])
        self.assertEqual(from_specs, from_mappings)
        self.assertEqual(from_specs.findings, from_strings.findings)
        self.assertEqual(from_specs.versions, from_strings.versions)

    def test_generator_input(self) -> None:
        report = lint(RouteSpec(path) for path in ["/v2/a", "/v2/b"])
        self.assertEqual(report.routes_checked, 2)
        self.assertTrue(report.clean)

    def test_duplicate_routes_are_counted_once(self) -> None:
        report = lint(
            [
                RouteSpec("/v2/users"),
                RouteSpec("/v2/users", "GET"),
                RouteSpec("/v2/users/"),
                RouteSpec("/v2/users?page=2"),
            ]
        )
        self.assertEqual(report.routes_checked, 1)
        self.assertTrue(report.clean)
        self.assertEqual(report.versions, ("2",))

    def test_unversioned_only_inventory_is_clean(self) -> None:
        report = lint(["/health", "/metrics", RouteSpec("/ready")])
        self.assertEqual(report.findings, ())
        self.assertEqual(report.versions, ())
        self.assertIsNone(report.latest_version)
        self.assertTrue(report.clean)

    def test_parameter_names_do_not_make_routes_duplicates(self) -> None:
        report = lint(["/v2/users/{id}", "/v2/users/{user_id}"])
        self.assertEqual(report.routes_checked, 2)
        self.assertTrue(report.clean)

    def test_deprecated_flag_alone_produces_no_finding(self) -> None:
        report = lint([RouteSpec("/v2/old", deprecated=True)])
        self.assertEqual(report.findings, ())
        self.assertTrue(report.clean)


class TestPathNormalisation(unittest.TestCase):
    def test_whitespace_slashes_query_and_fragment(self) -> None:
        report = lint(["  /v2//users/  ", "/api/v2/orders?limit=5#page", "/v2/3/users"])
        self.assertEqual(report.findings, ())
        self.assertEqual(report.versions, ("2",))

    def test_normalised_paths_are_reported(self) -> None:
        report = lint([" /v1/old ", "/v2/users"], deprecated_versions=["/v1"])
        self.assertEqual([f.path for f in report.findings], ["/v1/old", "/v1/old"])
        self.assertEqual([f.route for f in report.findings], ["GET /v1/old", "GET /v1/old"])

    def test_missing_leading_slash_and_case_insensitive_prefix(self) -> None:
        report = lint(["v2/users", "/API/V2/orders", "/V2/third"])
        self.assertEqual(report.versions, ("2",))
        self.assertEqual(report.findings, ())

    def test_normalised_paths_used_in_changes(self) -> None:
        report = lint(
            [{"path": " v2/users/ ", "method": "  get "}],
            previous=["/v2/users", RouteSpec("/v2/users", "GET")],
        )
        self.assertEqual(report.findings, ())
        self.assertTrue(report.clean)


class TestDeprecatedVersionReference(unittest.TestCase):
    def test_reports_each_reference_to_a_deprecated_version(self) -> None:
        routes = ["/v1/users", RouteSpec("/api/v1/users/{id}", "GET"), "/v2/users"]
        report = lint(routes, deprecated_versions=["/v1"])
        self.assertEqual(
            triples(report),
            [
                ("deprecated_version_reference", "warning", "GET /api/v1/users/{id}"),
                ("deprecated_version_reference", "warning", "GET /v1/users"),
                ("mixed_version_prefixes", "warning", "GET /api/v1/users/{id}"),
                ("mixed_version_prefixes", "warning", "GET /v1/users"),
            ],
        )
        finding = report.findings[0]
        self.assertEqual(finding.version, "1")
        self.assertEqual(finding.latest_version, "2")
        self.assertIn("v1", finding.message)
        self.assertIn("/api/v1/users/{id}", finding.message)
        self.assertEqual(report.deprecated_versions, ("1",))

    def test_accepts_several_ways_of_spelling_a_deprecated_version(self) -> None:
        for spelling in ["/v1", "/v1/", "/api/v1", "/api/v1/", "v1", "V1", "1", 1]:
            with self.subTest(spelling=spelling):
                report = lint(["/v1/users", "/v2/users"], deprecated_versions=[spelling])
                self.assertEqual(report.deprecated_versions, ("1",))
                self.assertEqual(
                    rules(report),
                    ["deprecated_version_reference", "mixed_version_prefixes"],
                )

    def test_a_route_path_under_a_deprecated_version_names_that_version(self) -> None:
        for spelling in ["/api/v1/users", "/v1/users/", "v1/users", "api/v1"]:
            with self.subTest(spelling=spelling):
                report = lint(["/v1/users", "/api/v1/orders"], deprecated_versions=[spelling])
                self.assertEqual(report.deprecated_versions, ("1",))
                self.assertEqual(
                    report.for_rule("deprecated_version_reference"),
                    report.findings[:2],
                )

    def test_latest_version_itself_can_be_deprecated(self) -> None:
        report = lint(["/v2/users"], deprecated_versions=["v2"])
        self.assertEqual(
            triples(report), [("deprecated_version_reference", "warning", "GET /v2/users")]
        )
        self.assertEqual(report.findings[0].latest_version, "2")

    def test_deprecated_version_not_present_reports_nothing(self) -> None:
        report = lint(["/v2/users"], deprecated_versions=["/v1"])
        self.assertEqual(report.findings, ())
        self.assertEqual(report.deprecated_versions, ("1",))

    def test_dotted_versions_are_compared_as_whole_versions(self) -> None:
        report = lint(["/v2.1/users", "/v2.2/users"], deprecated_versions=["v2.1"])
        finding = report.findings[0]
        self.assertEqual(finding.rule, "deprecated_version_reference")
        self.assertEqual(finding.route, "GET /v2.1/users")
        self.assertEqual(finding.version, "2.1")
        self.assertEqual(report.deprecated_versions, ("2.1",))

    def test_unversioned_routes_are_not_deprecated_references(self) -> None:
        report = lint(["/v2/users", "/health"], deprecated_versions=["/v2", "/v1"])
        self.assertEqual(
            rules(report), ["deprecated_version_reference", "unversioned_route"]
        )

    def test_versions_are_deduplicated_and_sorted(self) -> None:
        report = lint(
            ["/v10/a", "/v2/a", "/v1/a", "/v2/b"],
            deprecated_versions=["v10", "/v1", 2, "2"],
        )
        self.assertEqual(report.deprecated_versions, ("1", "2", "10"))

    def test_empty_deprecated_versions(self) -> None:
        self.assertTrue(lint(["/v2/users"], deprecated_versions=[]).clean)

    def test_deprecated_version_requires_a_version(self) -> None:
        for bad in ["latest", "", "/users", "v", "/api", None, True]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    lint(["/v2/users"], deprecated_versions=[bad])

    def test_deprecated_versions_must_be_an_iterable(self) -> None:
        for bad in ["v1", 5, {"v1": True}, object()]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    lint(["/v2/users"], deprecated_versions=bad)


class TestMixedVersionPrefixes(unittest.TestCase):
    def test_older_version_is_flagged_against_the_newest(self) -> None:
        routes = ["/v1/users", "/api/v1/orders", "/v2/users", "/api/v2/orders/{id}"]
        report = lint(routes)
        self.assertEqual(
            triples(report),
            [
                ("mixed_version_prefixes", "warning", "GET /api/v1/orders"),
                ("mixed_version_prefixes", "warning", "GET /v1/users"),
            ],
        )
        for finding in report.findings:
            self.assertEqual(finding.version, "1")
            self.assertEqual(finding.latest_version, "2")
            self.assertIn("v1", finding.message)
            self.assertIn("v2", finding.message)

    def test_api_mounted_routes_share_a_version_with_plain_routes(self) -> None:
        report = lint(["/api/v2/users", "/v2/orders"])
        self.assertEqual(report.findings, ())

    def test_latest_version_comes_from_any_route(self) -> None:
        report = lint(["/v1/a", "/v3/b"])
        self.assertEqual(report.latest_version, "3")
        self.assertEqual(report.versions, ("1", "3"))
        self.assertEqual([f.route for f in report.findings], ["GET /v1/a"])

    def test_dotted_versions_sort_numerically(self) -> None:
        report = lint(["/v2.9/a", "/v2.10/b"])
        self.assertEqual(report.versions, ("2.9", "2.10"))
        self.assertEqual(report.latest_version, "2.10")
        self.assertEqual([f.route for f in report.findings], ["GET /v2.9/a"])
        self.assertEqual(report.findings[0].latest_version, "2.10")

    def test_v10_is_newer_than_v2(self) -> None:
        report = lint(["/v2/a", "/v10/b"])
        self.assertEqual(report.latest_version, "10")
        self.assertEqual([f.route for f in report.findings], ["GET /v2/a"])

    def test_leading_zero_versions_are_kept_as_written(self) -> None:
        report = lint(["/v02/a"])
        self.assertEqual(report.latest_version, "02")
        self.assertEqual(report.findings, ())

    def test_version_must_start_with_v(self) -> None:
        report = lint(["/2/users", "/v2/users"])
        self.assertEqual(
            triples(report), [("unversioned_route", "warning", "GET /2/users")]
        )

    def test_version_segment_must_be_numeric(self) -> None:
        report = lint(["/v2x/users", "/v2/users"])
        self.assertEqual(
            triples(report), [("unversioned_route", "warning", "GET /v2x/users")]
        )

    def test_version_word_alone_is_not_a_version_prefix(self) -> None:
        report = lint(["/version/users", "/v2/users"])
        self.assertEqual(report.versions, ("2",))
        self.assertEqual(paths(report), ["/version/users"])

    def test_uppercase_api_segment_is_recognised(self) -> None:
        report = lint(["/API/v2/users", "/v1/users"])
        self.assertEqual(report.versions, ("1", "2"))
        self.assertEqual(paths(report), ["/v1/users"])

    def test_version_must_be_the_first_segment(self) -> None:
        report = lint(["/users/v1", "/v2/users"])
        self.assertEqual(report.versions, ("2",))
        self.assertEqual(paths(report), ["/users/v1"])

    def test_bare_version_path_is_recognised(self) -> None:
        report = lint(["/v1", "/v2/users"])
        self.assertEqual(report.versions, ("1", "2"))
        self.assertEqual(report.findings[0].version, "1")

    def test_every_older_version_is_flagged_not_only_the_previous_one(self) -> None:
        report = lint(["/v1/a", "/v2/b", "/v3/c"])
        self.assertEqual([f.route for f in report.findings], ["GET /v1/a", "GET /v2/b"])
        self.assertEqual([f.latest_version for f in report.findings], ["3", "3"])


class TestUnversionedRoute(unittest.TestCase):
    def test_reported_when_other_routes_are_versioned(self) -> None:
        report = lint(["/v2/users", "/health", "/metrics"])
        self.assertEqual(
            triples(report),
            [
                ("unversioned_route", "warning", "GET /health"),
                ("unversioned_route", "warning", "GET /metrics"),
            ],
        )
        finding = report.findings[0]
        self.assertIsNone(finding.version)
        self.assertEqual(finding.latest_version, "2")
        self.assertIn("v2", finding.message)

    def test_suppressed_by_require_version_prefix_false(self) -> None:
        report = lint(["/v2/users", "/health"], require_version_prefix=False)
        self.assertEqual(report.findings, ())

    def test_require_version_prefix_false_keeps_other_rules(self) -> None:
        report = lint(["/v1/users", "/v2/users", "/health"], require_version_prefix=False)
        self.assertEqual(rules(report), ["mixed_version_prefixes"])

    def test_not_reported_when_nothing_is_versioned(self) -> None:
        self.assertTrue(lint(["/health", "/"]).clean)

    def test_root_path_is_unversioned(self) -> None:
        report = lint(["/v2/users", "/"])
        self.assertEqual(triples(report), [("unversioned_route", "warning", "GET /")])


class TestBreakingChanges(unittest.TestCase):
    def test_identical_inventories_have_no_changes(self) -> None:
        routes = [RouteSpec("/v2/users"), RouteSpec("/v2/orders", "POST")]
        report = lint(routes, previous=list(routes))
        self.assertEqual(report.findings, ())
        self.assertTrue(report.clean)

    def test_removed_route_is_an_error(self) -> None:
        report = lint(["/v2/users"], previous=["/v2/users", "/v2/orders"])
        self.assertEqual(
            triples(report), [("method_removed", "error", "GET /v2/orders")]
        )
        finding = report.findings[0]
        self.assertEqual(finding.version, "2")
        self.assertEqual(finding.latest_version, "2")
        self.assertIn("/v2/orders", finding.message)
        self.assertFalse(report.ok)
        self.assertFalse(report.clean)

    def test_removed_route_last_seen_in_an_older_version_carries_that_version(self) -> None:
        report = lint(["/v2/users"], previous=["/v2/users", "/v1/orders"])
        self.assertEqual(
            triples(report), [("method_removed", "error", "GET /v1/orders")]
        )
        self.assertEqual(report.findings[0].version, "1")
        self.assertEqual(report.findings[0].latest_version, "2")
        self.assertEqual(report.deprecated_versions, ("1",))

    def test_removed_method_on_a_kept_path_is_an_error(self) -> None:
        report = lint(
            [RouteSpec("/v2/orders", "GET")],
            previous=[RouteSpec("/v2/orders", "GET"), RouteSpec("/v2/orders", "POST")],
        )
        self.assertEqual(
            triples(report), [("method_removed", "error", "POST /v2/orders")]
        )

    def test_added_method_and_route_are_informational(self) -> None:
        report = lint(
            [RouteSpec("/v2/users"), RouteSpec("/v2/users", "POST"), RouteSpec("/v2/audit")],
            previous=[RouteSpec("/v2/users")],
        )
        self.assertEqual(
            triples(report),
            [
                ("method_added", "info", "GET /v2/audit"),
                ("method_added", "info", "POST /v2/users"),
            ],
        )
        self.assertTrue(report.ok)
        self.assertFalse(report.clean)
        self.assertEqual(report.severity_totals, {"error": 0, "warning": 0, "info": 2})

    def test_all_severities_are_classified(self) -> None:
        report = lint(
            [RouteSpec("/v2/kept"), RouteSpec("/v2/new")],
            previous=[RouteSpec("/v2/kept"), RouteSpec("/v2/gone")],
        )
        self.assertEqual(report.severity_totals, {"error": 1, "warning": 0, "info": 1})
        self.assertFalse(report.ok)

    def test_first_inventory_reports_no_changes(self) -> None:
        report = lint(["/v2/users", "/v1/orders"])
        self.assertNotIn("method_added", rules(report))
        self.assertNotIn("method_removed", rules(report))

    def test_empty_previous_reports_every_route_as_added(self) -> None:
        report = lint(["/v2/users", "/v2/orders"], previous=[])
        self.assertEqual(
            triples(report),
            [
                ("method_added", "info", "GET /v2/orders"),
                ("method_added", "info", "GET /v2/users"),
            ],
        )
        self.assertEqual(report.findings[0].latest_version, "2")

    def test_emptied_inventory_reports_every_previous_route_removed(self) -> None:
        report = lint([], previous=["/v2/users", RouteSpec("/v2/orders", "POST")])
        self.assertEqual(
            triples(report),
            [
                ("method_removed", "error", "POST /v2/orders"),
                ("method_removed", "error", "GET /v2/users"),
            ],
        )
        self.assertEqual(report.deprecated_versions, ("2",))

    def test_renamed_path_parameter_is_an_error(self) -> None:
        report = lint(
            [RouteSpec("/v2/users/{id}")],
            previous=[RouteSpec("/v2/users/{user_id}")],
        )
        self.assertEqual(
            triples(report),
            [("path_parameter_renamed", "error", "GET /v2/users/{id}")],
        )
        finding = report.findings[0]
        self.assertIn("{user_id}", finding.message)
        self.assertIn("{id}", finding.message)
        self.assertEqual(finding.version, "2")
        self.assertFalse(report.ok)

    def test_renamed_second_parameter_is_an_error(self) -> None:
        report = lint(
            [RouteSpec("/v2/orgs/{org}/users/{user_id}")],
            previous=[RouteSpec("/v2/orgs/{org}/users/{id}")],
        )
        self.assertEqual(rules(report), ["path_parameter_renamed"])

    def test_swapped_parameter_names_are_an_error(self) -> None:
        report = lint(
            [RouteSpec("/v2/{a}/{b}")],
            previous=[RouteSpec("/v2/{b}/{a}")],
        )
        self.assertEqual(rules(report), ["path_parameter_renamed"])

    def test_added_parameter_is_a_removal_and_an_addition(self) -> None:
        report = lint([RouteSpec("/v2/users/{id}")], previous=[RouteSpec("/v2/users")])
        self.assertEqual(
            triples(report),
            [
                ("method_removed", "error", "GET /v2/users"),
                ("method_added", "info", "GET /v2/users/{id}"),
            ],
        )

    def test_removed_parameter_is_a_removal_and_an_addition(self) -> None:
        report = lint([RouteSpec("/v2/users")], previous=[RouteSpec("/v2/users/{id}")])
        self.assertEqual(
            triples(report),
            [
                ("method_removed", "error", "GET /v2/users/{id}"),
                ("method_added", "info", "GET /v2/users"),
            ],
        )

    def test_unrenamed_parameters_are_not_flagged(self) -> None:
        report = lint(
            [RouteSpec("/v2/users/{id}/orders/{order_id}", "post")],
            previous=[RouteSpec("/v2/users/{id}/orders/{order_id}", "POST")],
        )
        self.assertEqual(report.findings, ())

    def test_parameter_rename_is_per_method(self) -> None:
        report = lint(
            [RouteSpec("/v2/users/{id}", "GET"), RouteSpec("/v2/users/{user_id}", "POST")],
            previous=[
                RouteSpec("/v2/users/{user_id}", "GET"),
                RouteSpec("/v2/users/{id}", "POST"),
            ],
        )
        self.assertEqual(
            triples(report),
            [
                ("path_parameter_renamed", "error", "GET /v2/users/{id}"),
                ("path_parameter_renamed", "error", "POST /v2/users/{user_id}"),
            ],
        )

    def test_parameter_name_change_without_matching_path_is_a_removal(self) -> None:
        report = lint([RouteSpec("/v2/members/{id}")], previous=[RouteSpec("/v2/users/{id}")])
        self.assertEqual(
            triples(report),
            [
                ("method_removed", "error", "GET /v2/users/{id}"),
                ("method_added", "info", "GET /v2/members/{id}"),
            ],
        )

    def test_literal_segment_does_not_match_a_parameter(self) -> None:
        report = lint([RouteSpec("/v2/users/{id}")], previous=[RouteSpec("/v2/users/me")])
        self.assertEqual(
            triples(report),
            [
                ("method_removed", "error", "GET /v2/users/me"),
                ("method_added", "info", "GET /v2/users/{id}"),
            ],
        )

    def test_method_change_is_a_removal_and_an_addition(self) -> None:
        report = lint(
            [RouteSpec("/v2/orders", "PUT")],
            previous=[RouteSpec("/v2/orders", "POST")],
        )
        self.assertEqual(
            triples(report),
            [
                ("method_removed", "error", "POST /v2/orders"),
                ("method_added", "info", "PUT /v2/orders"),
            ],
        )

    def test_version_change_is_reported_as_removal_of_the_old_route(self) -> None:
        report = lint(["/v2/users"], previous=["/v1/users"])
        self.assertEqual(
            triples(report),
            [
                ("method_removed", "error", "GET /v1/users"),
                ("method_added", "info", "GET /v2/users"),
            ],
        )
        self.assertEqual(report.deprecated_versions, ("1",))
        self.assertEqual(report.findings[0].version, "1")

    def test_explicit_deprecated_versions_override_the_implied_ones(self) -> None:
        report = lint(["/v2/users"], previous=["/v1/users"], deprecated_versions=[])
        self.assertEqual(report.deprecated_versions, ())
        self.assertEqual(rules(report), ["method_removed", "method_added"])

    def test_implied_deprecated_versions_include_every_dropped_version(self) -> None:
        report = lint(["/v3/users"], previous=["/v1/users", "/v2/orders", "/v3/items"])
        self.assertEqual(report.deprecated_versions, ("1", "2"))

    def test_previous_may_use_mappings_and_generators(self) -> None:
        report = lint(
            [{"path": "/v2/users", "method": "GET"}],
            previous=({"path": p} for p in ["/v2/users", "/v2/orders"]),
        )
        self.assertEqual(
            triples(report), [("method_removed", "error", "GET /v2/orders")]
        )

    def test_previous_input_is_not_mutated(self) -> None:
        previous_routes = [{"path": "/v2/users", "method": "get"}]
        snapshot = json.dumps(previous_routes)
        lint(["/v2/users"], previous=previous_routes)
        self.assertEqual(json.dumps(previous_routes), snapshot)

    def test_previous_duplicates_are_counted_once(self) -> None:
        report = lint(
            ["/v2/users"],
            previous=["/v2/users", "/v2/users/", RouteSpec("/v2/users", "GET")],
        )
        self.assertEqual(report.findings, ())


class TestOrderingAndDeterminism(unittest.TestCase):
    def test_findings_follow_rule_order_then_path_and_method(self) -> None:
        routes = [
            RouteSpec("/v1/z", "POST"),
            RouteSpec("/v1/a", "GET"),
            RouteSpec("/v1/a", "DELETE"),
            RouteSpec("/v1/old", deprecated=True),
            RouteSpec("/v2/users"),
            RouteSpec("/v2/orders"),
            RouteSpec("/health"),
        ]
        report = lint(routes, deprecated_versions=["/v1"])
        self.assertEqual(
            [(f.rule, f.path, f.method) for f in report.findings],
            [
                ("deprecated_version_reference", "/v1/a", "DELETE"),
                ("deprecated_version_reference", "/v1/a", "GET"),
                ("deprecated_version_reference", "/v1/old", "GET"),
                ("deprecated_version_reference", "/v1/z", "POST"),
                ("mixed_version_prefixes", "/v1/a", "DELETE"),
                ("mixed_version_prefixes", "/v1/a", "GET"),
                ("mixed_version_prefixes", "/v1/old", "GET"),
                ("mixed_version_prefixes", "/v1/z", "POST"),
                ("unversioned_route", "/health", "GET"),
            ],
        )

    def test_report_is_independent_of_input_order(self) -> None:
        routes = [
            RouteSpec("/v1/users", "GET"),
            RouteSpec("/v1/users", "POST"),
            RouteSpec("/v2/users", "GET"),
            RouteSpec("/v2/users", "POST"),
            RouteSpec("/v2/orders/{id}"),
            RouteSpec("/health"),
        ]
        previous = [
            RouteSpec("/v1/users", "GET"),
            RouteSpec("/v1/orders", "POST"),
            RouteSpec("/v2/users", "GET"),
            RouteSpec("/v2/users/{user_id}", "POST"),
        ]
        forward = lint(routes, previous=previous, deprecated_versions=["/v1"])
        backward = lint(
            list(reversed(routes)),
            previous=list(reversed(previous)),
            deprecated_versions=["/v1"],
        )
        self.assertEqual(forward, backward)
        self.assertEqual(forward.to_dict(), backward.to_dict())

    def test_report_is_stable_across_calls(self) -> None:
        routes = ["/v1/a", "/v2/b", "/health"]
        first = lint(routes, deprecated_versions=["/v1"])
        second = lint(routes, deprecated_versions=["/v1"])
        self.assertEqual(first, second)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_every_rule_can_occur_in_one_report(self) -> None:
        report = lint(
            [
                RouteSpec("/v1/legacy"),
                RouteSpec("/v1/kept/{new_id}"),
                RouteSpec("/v2/users"),
                RouteSpec("/v2/added"),
                RouteSpec("/health"),
            ],
            previous=[
                RouteSpec("/v1/legacy"),
                RouteSpec("/v1/kept/{old_id}"),
                RouteSpec("/v2/users"),
                RouteSpec("/v2/removed"),
            ],
            deprecated_versions=["/v1"],
        )
        self.assertEqual(
            [(f.rule, f.route) for f in report.findings],
            [
                ("deprecated_version_reference", "GET /v1/kept/{new_id}"),
                ("deprecated_version_reference", "GET /v1/legacy"),
                ("mixed_version_prefixes", "GET /v1/kept/{new_id}"),
                ("mixed_version_prefixes", "GET /v1/legacy"),
                ("unversioned_route", "GET /health"),
                ("method_removed", "GET /v2/removed"),
                ("path_parameter_renamed", "GET /v1/kept/{new_id}"),
                ("method_added", "GET /health"),
                ("method_added", "GET /v2/added"),
            ],
        )
        self.assertEqual(
            report.rule_totals,
            {
                "deprecated_version_reference": 2,
                "mixed_version_prefixes": 2,
                "unversioned_route": 1,
                "method_removed": 1,
                "path_parameter_renamed": 1,
                "method_added": 2,
            },
        )
        self.assertEqual(set(rules(report)), set(RULES))
        self.assertEqual(report.for_rule("method_added"), report.findings[-2:])
        with self.assertRaises(ValueError):
            report.for_rule("not-a-rule")

    def test_for_rule_returns_findings_in_report_order(self) -> None:
        report = lint(["/v2/users", "/health", "/docs"])
        unversioned = report.for_rule("unversioned_route")
        self.assertEqual([f.path for f in unversioned], ["/docs", "/health"])
        expected = tuple(f for f in report.findings if f.rule == "unversioned_route")
        self.assertEqual(unversioned, expected)
        self.assertEqual(report.for_rule("method_removed"), ())

    def test_rules_are_ordered_as_declared(self) -> None:
        report = lint(
            ["/v1/kept/{id}", "/v2/users", "/health"],
            previous=["/v1/kept/{old}", "/v2/gone"],
            deprecated_versions=["/v1"],
        )
        order = [RULES.index(rule) for rule in rules(report)]
        self.assertEqual(order, sorted(order))


class TestReportAndSerialisation(unittest.TestCase):
    def test_totals_match_findings(self) -> None:
        report = lint(
            ["/v1/users", "/v2/users", "/v2/orders"],
            previous=["/v2/users", "/v2/orders", "/v2/removed"],
            deprecated_versions=["/v1"],
        )
        rules_in_findings = rules(report)
        self.assertEqual(
            report.rule_totals, {rule: rules_in_findings.count(rule) for rule in RULES}
        )
        self.assertEqual(sum(report.severity_totals.values()), report.total_findings)
        self.assertEqual(report.total_findings, len(report.findings))

    def test_to_dict_round_trips_through_json(self) -> None:
        report = lint(
            ["/v1/users", "/v2/users", "/health"],
            previous=["/v2/users", "/v2/users/{id}"],
            deprecated_versions=["/v1"],
        )
        payload = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(set(payload), REPORT_KEYS)
        self.assertEqual(payload["routes_checked"], report.routes_checked)
        self.assertEqual(payload["versions"], list(report.versions))
        self.assertEqual(payload["latest_version"], report.latest_version)
        self.assertEqual(payload["deprecated_versions"], list(report.deprecated_versions))
        self.assertEqual(payload["total_findings"], report.total_findings)
        self.assertEqual(payload["rule_totals"], report.rule_totals)
        self.assertEqual(payload["severity_totals"], report.severity_totals)
        self.assertEqual(payload["clean"], report.clean)
        self.assertEqual(payload["ok"], report.ok)
        self.assertEqual(len(payload["findings"]), report.total_findings)
        for item, finding in zip(payload["findings"], report.findings):
            self.assertEqual(set(item), FINDING_KEYS)
            self.assertEqual(item["rule"], finding.rule)
            self.assertEqual(item["severity"], finding.severity)
            self.assertEqual(item["method"], finding.method)
            self.assertEqual(item["path"], finding.path)
            self.assertEqual(item["version"], finding.version)
            self.assertEqual(item["latest_version"], finding.latest_version)
            self.assertEqual(item["message"], finding.message)
            self.assertEqual(item["route"], finding.route)

    def test_to_dict_of_clean_report(self) -> None:
        payload = lint([]).to_dict()
        self.assertEqual(set(payload), REPORT_KEYS)
        self.assertEqual(payload["findings"], [])
        self.assertEqual(payload["routes_checked"], 0)
        self.assertTrue(payload["clean"])

    def test_report_and_findings_are_frozen(self) -> None:
        report = lint(["/v1/users", "/v2/users"], deprecated_versions=["/v1"])
        with self.assertRaises(FrozenInstanceError):
            report.routes_checked = 0  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            report.findings[0].rule = "other"  # type: ignore[misc]
        self.assertIsInstance(report.findings, tuple)
        self.assertIsInstance(report.findings[0], VersionLintFinding)

    def test_finding_route_property(self) -> None:
        report = lint([RouteSpec("/v2/users/{id}", "patch")], previous=[])
        finding = report.findings[0]
        self.assertEqual(finding.route, "PATCH /v2/users/{id}")
        self.assertEqual(finding.to_dict()["route"], finding.route)

    def test_report_to_dict_is_json_serialisable_without_sets(self) -> None:
        payload = lint(["/v1/a", "/v2/b", "/health"], deprecated_versions=["/v1"]).to_dict()
        self.assertEqual(json.loads(json.dumps(payload)), payload)


class TestInputValidation(unittest.TestCase):
    def test_empty_path_is_rejected(self) -> None:
        for bad in ["", "   ", "?x=1", "#top"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    lint([bad])

    def test_root_path_is_allowed(self) -> None:
        self.assertEqual(lint(["/"]).routes_checked, 1)

    def test_non_string_path_is_rejected(self) -> None:
        for bad in [None, 2, ["/v2/users"], {"path": "/v2/users"}]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    lint([RouteSpec(bad)])  # type: ignore[arg-type]

    def test_unknown_http_method_is_rejected(self) -> None:
        for bad in ["PROPFIND", "FETCH", "get post", ""]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    lint([RouteSpec("/v2/users", bad)])

    def test_method_must_be_a_string(self) -> None:
        for bad in [5, None, ["GET"]]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    lint([RouteSpec("/v2/users", bad)])  # type: ignore[arg-type]

    def test_mapping_without_path_is_rejected(self) -> None:
        for bad in [{}, {"method": "GET"}, {"path": None}]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    lint([bad])

    def test_unknown_mapping_fields_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            lint([{"path": "/v2/users", "route": "users"}])

    def test_mapping_fields_accept_non_string_method_and_truthy_flag(self) -> None:
        report = lint([{"path": "/v2/users", "method": "post", "deprecated": 1}])
        self.assertTrue(report.clean)

    def test_mapping_with_none_method_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            lint([{"path": "/v2/users", "method": None}])

    def test_route_entries_must_be_routes(self) -> None:
        for bad in [None, 42, object(), ("GET", "/v2/users")]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    lint([bad])

    def test_routes_must_be_iterable_not_a_string_or_mapping(self) -> None:
        for bad in ["/v2/users", {"path": "/v2/users"}, 5]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    lint(bad)

    def test_previous_is_validated_too(self) -> None:
        with self.assertRaises(ValueError):
            lint(["/v2/users"], previous=["/v2/users", ""])
        with self.assertRaises(ValueError):
            lint(["/v2/users"], previous=[RouteSpec("/v2/users", "BREW")])
        with self.assertRaises(TypeError):
            lint(["/v2/users"], previous="/v2/users")

    def test_malformed_path_parameters_are_rejected(self) -> None:
        for bad in ["/v2/users/{}", "/v2/users/{ id }", "/v2/users/{a/b}"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    lint([bad])

    def test_unbalanced_path_parameter_braces_are_rejected(self) -> None:
        for bad in ["/v2/users/{", "/v2/users/}", "/v2/users/{a{b}", "/v2/users/{a}/}"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    lint([bad])

    def test_braces_are_allowed_in_other_segments(self) -> None:
        report = lint(["/v2/users/{id}"])
        self.assertEqual(report.routes_checked, 1)
        self.assertTrue(report.clean)

    def test_path_with_whitespace_inside_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            lint(["/v2/my users"])

    def test_error_mentions_the_offending_value(self) -> None:
        with self.assertRaises(ValueError) as caught:
            lint([RouteSpec("/v2/users", "PROPFIND")])
        self.assertIn("PROPFIND", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            lint(["/v2/users"], deprecated_versions=["2024-01-01"])
        self.assertIn("2024-01-01", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
