import dataclasses
import unittest

from repo_ready.pg_ddl_statement_timeout_planner import (
    DEFAULT_CLASS_BUDGETS_MS,
    MAX_TIMEOUT_MS,
    EndpointTimeout,
    TimeoutPlan,
    format_set_local,
    parse_route,
    plan_statement_timeouts,
    render_sql,
)

ENDPOINTS = [
    {"route": "post /reports/export", "latency_class": "batch"},
    {"route": "GET /repos/{id}", "latency_class": "Interactive", "observed_p99_ms": 400},
    {"route": "GET /health", "latency_class": "realtime"},
    {"route": "PUT /repos/{id}", "latency_class": "standard", "timeout_ms": 8000},
]


class TestPlan(unittest.TestCase):
    def setUp(self) -> None:
        self.plan = plan_statement_timeouts(ENDPOINTS)
        self.by_route = {endpoint.route: endpoint for endpoint in self.plan.endpoints}

    def test_returns_plan(self) -> None:
        self.assertIsInstance(self.plan, TimeoutPlan)
        self.assertTrue(all(isinstance(e, EndpointTimeout) for e in self.plan.endpoints))

    def test_sorted_by_path_then_method(self) -> None:
        self.assertEqual(
            [endpoint.route for endpoint in self.plan.endpoints],
            ["GET /health", "POST /reports/export", "GET /repos/{id}", "PUT /repos/{id}"],
        )

    def test_class_budgets_assigned(self) -> None:
        self.assertEqual(self.by_route["GET /health"].timeout_ms, 250)
        self.assertEqual(self.by_route["GET /repos/{id}"].timeout_ms, 1000)
        self.assertEqual(self.by_route["POST /reports/export"].timeout_ms, 60000)

    def test_class_name_normalized(self) -> None:
        self.assertEqual(self.by_route["GET /repos/{id}"].latency_class, "interactive")

    def test_override_replaces_class_budget(self) -> None:
        endpoint = self.by_route["PUT /repos/{id}"]
        self.assertEqual(endpoint.timeout_ms, 8000)
        self.assertTrue(endpoint.overridden)
        self.assertFalse(self.by_route["GET /health"].overridden)

    def test_statement(self) -> None:
        self.assertEqual(
            self.by_route["GET /health"].statement,
            "SET LOCAL statement_timeout = '250ms';",
        )

    def test_no_warnings_when_p99_below_budget(self) -> None:
        self.assertTrue(self.plan.ok)
        self.assertEqual(self.by_route["GET /repos/{id}"].observed_p99_ms, 400)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(plan_statement_timeouts(list(reversed(ENDPOINTS))), self.plan)

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.plan.endpoints[0].timeout_ms = 1  # type: ignore[misc]

    def test_to_dict(self) -> None:
        data = self.plan.to_dict()
        self.assertTrue(data["ok"])
        self.assertEqual(data["class_budgets_ms"], dict(DEFAULT_CLASS_BUDGETS_MS))
        self.assertEqual(
            data["endpoints"][0],
            {
                "route": "GET /health",
                "latency_class": "realtime",
                "timeout_ms": 250,
                "overridden": False,
                "observed_p99_ms": None,
                "statement": "SET LOCAL statement_timeout = '250ms';",
                "warnings": [],
            },
        )

    def test_empty_input(self) -> None:
        plan = plan_statement_timeouts([])
        self.assertEqual(plan.endpoints, ())
        self.assertTrue(plan.ok)

    def test_accepts_generator(self) -> None:
        plan = plan_statement_timeouts(e for e in ENDPOINTS)
        self.assertEqual(plan, self.plan)


class TestWarnings(unittest.TestCase):
    def test_p99_at_budget_warns(self) -> None:
        plan = plan_statement_timeouts(
            [{"route": "GET /a", "latency_class": "realtime", "observed_p99_ms": 250}]
        )
        self.assertFalse(plan.ok)
        self.assertEqual(
            plan.endpoints[0].warnings,
            ("observed p99 250ms meets or exceeds the 250ms budget",),
        )

    def test_p99_above_override_warns(self) -> None:
        plan = plan_statement_timeouts(
            [{"route": "GET /a", "latency_class": "batch", "timeout_ms": 100, "observed_p99_ms": 150}]
        )
        self.assertEqual(len(plan.endpoints[0].warnings), 1)

    def test_zero_p99_is_allowed(self) -> None:
        plan = plan_statement_timeouts(
            [{"route": "GET /a", "latency_class": "realtime", "observed_p99_ms": 0}]
        )
        self.assertTrue(plan.ok)


class TestCustomBudgets(unittest.TestCase):
    def test_replace_default_class(self) -> None:
        plan = plan_statement_timeouts(
            [{"route": "GET /a", "latency_class": "realtime"}], budgets={"REALTIME": 100}
        )
        self.assertEqual(plan.endpoints[0].timeout_ms, 100)
        self.assertIn(("realtime", 100), plan.class_budgets_ms)

    def test_add_new_class(self) -> None:
        plan = plan_statement_timeouts(
            [{"route": "POST /migrate", "latency_class": "migration"}],
            budgets={"migration": 600_000},
        )
        self.assertEqual(plan.endpoints[0].timeout_ms, 600_000)

    def test_defaults_not_mutated(self) -> None:
        plan_statement_timeouts([], budgets={"realtime": 1})
        self.assertEqual(DEFAULT_CLASS_BUDGETS_MS["realtime"], 250)

    def test_class_budgets_sorted(self) -> None:
        plan = plan_statement_timeouts([], budgets={"aaa": 5})
        names = [name for name, _ in plan.class_budgets_ms]
        self.assertEqual(names, sorted(names))


class TestRenderSql(unittest.TestCase):
    def test_render(self) -> None:
        plan = plan_statement_timeouts(
            [
                {"route": "GET /b", "latency_class": "standard", "timeout_ms": 7000},
                {"route": "GET /a", "latency_class": "realtime", "observed_p99_ms": 300},
            ]
        )
        self.assertEqual(
            render_sql(plan),
            "-- Per-endpoint statement_timeout budgets, generated by repo-ready.\n"
            "-- The Ormas team\n"
            "\n"
            "-- GET /a (realtime)\n"
            "-- warning: observed p99 300ms meets or exceeds the 250ms budget\n"
            "SET LOCAL statement_timeout = '250ms';\n"
            "\n"
            "-- GET /b (override)\n"
            "SET LOCAL statement_timeout = '7000ms';\n",
        )

    def test_render_empty(self) -> None:
        text = render_sql(plan_statement_timeouts([]))
        self.assertTrue(text.endswith("-- The Ormas team\n"))


class TestHelpers(unittest.TestCase):
    def test_parse_route(self) -> None:
        self.assertEqual(parse_route("  delete   /repos/{id} "), ("DELETE", "/repos/{id}"))

    def test_format_set_local_bounds(self) -> None:
        self.assertEqual(format_set_local(1), "SET LOCAL statement_timeout = '1ms';")
        self.assertEqual(
            format_set_local(MAX_TIMEOUT_MS), f"SET LOCAL statement_timeout = '{MAX_TIMEOUT_MS}ms';"
        )

    def test_format_set_local_invalid(self) -> None:
        for value in (0, -1, MAX_TIMEOUT_MS + 1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                format_set_local(value)
        for value in (True, 1.5, "100"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                format_set_local(value)  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def assert_plan_raises(self, error: type[Exception], endpoints: object, **kwargs: object) -> None:
        with self.assertRaises(error):
            plan_statement_timeouts(endpoints, **kwargs)  # type: ignore[arg-type]

    def test_endpoints_not_iterable_of_mappings(self) -> None:
        for endpoints in (None, 5, "GET /a", {"route": "GET /a", "latency_class": "realtime"}):
            with self.subTest(endpoints=endpoints):
                self.assert_plan_raises(TypeError, endpoints)

    def test_endpoint_not_mapping(self) -> None:
        self.assert_plan_raises(TypeError, ["GET /a"])

    def test_missing_fields(self) -> None:
        self.assert_plan_raises(ValueError, [{"latency_class": "realtime"}])
        self.assert_plan_raises(ValueError, [{"route": "GET /a"}])

    def test_malformed_routes(self) -> None:
        for route in ("", "GET", "GET /a extra", "FETCH /a", "GET a"):
            with self.subTest(route=route):
                self.assert_plan_raises(ValueError, [{"route": route, "latency_class": "realtime"}])

    def test_route_wrong_type(self) -> None:
        self.assert_plan_raises(TypeError, [{"route": 1, "latency_class": "realtime"}])

    def test_unknown_class(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown latency class 'turbo'"):
            plan_statement_timeouts([{"route": "GET /a", "latency_class": "turbo"}])

    def test_bad_class_name(self) -> None:
        self.assert_plan_raises(ValueError, [{"route": "GET /a", "latency_class": "  "}])
        self.assert_plan_raises(TypeError, [{"route": "GET /a", "latency_class": None}])

    def test_duplicate_route(self) -> None:
        endpoints = [
            {"route": "GET /a", "latency_class": "realtime"},
            {"route": "get /a", "latency_class": "batch"},
        ]
        with self.assertRaisesRegex(ValueError, "duplicate route 'GET /a'"):
            plan_statement_timeouts(endpoints)

    def test_bad_override(self) -> None:
        for value, error in ((0, ValueError), (-5, ValueError), (False, TypeError), (2.5, TypeError)):
            with self.subTest(value=value):
                self.assert_plan_raises(
                    error, [{"route": "GET /a", "latency_class": "realtime", "timeout_ms": value}]
                )

    def test_bad_observed_p99(self) -> None:
        for value, error in ((-1, ValueError), (True, TypeError), ("10", TypeError)):
            with self.subTest(value=value):
                self.assert_plan_raises(
                    error, [{"route": "GET /a", "latency_class": "realtime", "observed_p99_ms": value}]
                )

    def test_bad_budgets(self) -> None:
        self.assert_plan_raises(TypeError, [], budgets=[("realtime", 1)])
        self.assert_plan_raises(ValueError, [], budgets={"realtime": 0})
        self.assert_plan_raises(TypeError, [], budgets={"realtime": "1s"})
        self.assert_plan_raises(TypeError, [], budgets={1: 100})
        self.assert_plan_raises(ValueError, [], budgets={"": 100})


if __name__ == "__main__":
    unittest.main()
