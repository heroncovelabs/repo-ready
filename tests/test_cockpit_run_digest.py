import unittest

from repo_ready.cockpit_run_digest import render_cockpit_digest

HEALTHY_HEALTH = {
    "status": "healthy",
    "utilization_pct": 37.5,
    "events": ["deploy finished", "cache warmed"],
}
PASSING_GUARDRAILS = {"passed": True}

HEALTHY_EXPECTED = (
    "# Cockpit digest: run-42\n"
    "\n"
    "- **Health status:** healthy\n"
    "- **Utilization:** 37.5%\n"
    "- **Guardrails:** PASSED\n"
    "\n"
    "## Guardrail failures\n"
    "\n"
    "- None\n"
    "\n"
    "## Recent events\n"
    "\n"
    "- deploy finished\n"
    "- cache warmed\n"
)


class TestHealthyRun(unittest.TestCase):
    def test_exact_digest_for_healthy_run(self) -> None:
        result = render_cockpit_digest("run-42", HEALTHY_HEALTH, PASSING_GUARDRAILS)
        self.assertEqual(result, HEALTHY_EXPECTED)

    def test_deterministic_output(self) -> None:
        first = render_cockpit_digest("run-42", HEALTHY_HEALTH, PASSING_GUARDRAILS)
        second = render_cockpit_digest("run-42", HEALTHY_HEALTH, PASSING_GUARDRAILS)
        self.assertEqual(first, second)

    def test_integer_utilization_has_no_decimal(self) -> None:
        health = {"status": "healthy", "utilization_pct": 80}
        result = render_cockpit_digest("run-1", health, PASSING_GUARDRAILS)
        self.assertIn("- **Utilization:** 80%\n", result)

    def test_no_events_renders_placeholder(self) -> None:
        health = {"status": "healthy", "utilization_pct": 0}
        result = render_cockpit_digest("run-1", health, PASSING_GUARDRAILS)
        self.assertTrue(result.endswith("## Recent events\n\n- No recent events\n"))

    def test_boundary_utilization_values_accepted(self) -> None:
        for value in (0, 100):
            health = {"status": "healthy", "utilization_pct": value}
            result = render_cockpit_digest("run-1", health, PASSING_GUARDRAILS)
            self.assertIn(f"- **Utilization:** {value}%\n", result)

    def test_run_id_surrounding_whitespace_is_stripped(self) -> None:
        result = render_cockpit_digest("  run-7  ", HEALTHY_HEALTH, PASSING_GUARDRAILS)
        self.assertTrue(result.startswith("# Cockpit digest: run-7\n"))


class TestCriticalRun(unittest.TestCase):
    def test_critical_status_and_utilization_rendered(self) -> None:
        health = {
            "status": "critical",
            "utilization_pct": 99.5,
            "events": ["disk almost full"],
        }
        result = render_cockpit_digest("run-9", health, PASSING_GUARDRAILS)
        self.assertIn("- **Health status:** critical\n", result)
        self.assertIn("- **Utilization:** 99.5%\n", result)
        self.assertIn("- disk almost full\n", result)

    def test_events_keep_given_order(self) -> None:
        health = {"status": "critical", "utilization_pct": 90, "events": ["first", "second", "third"]}
        result = render_cockpit_digest("run-9", health, PASSING_GUARDRAILS)
        self.assertTrue(result.endswith("- first\n- second\n- third\n"))


class TestFailingGuardrails(unittest.TestCase):
    def test_failed_guardrails_with_failures_listed(self) -> None:
        guardrails = {"passed": False, "failures": ["no-secrets", "coverage floor"]}
        result = render_cockpit_digest("run-3", HEALTHY_HEALTH, guardrails)
        self.assertIn("- **Guardrails:** FAILED\n", result)
        self.assertIn(
            "## Guardrail failures\n\n- no-secrets\n- coverage floor\n\n## Recent events\n",
            result,
        )

    def test_failed_guardrails_without_named_failures(self) -> None:
        result = render_cockpit_digest("run-3", HEALTHY_HEALTH, {"passed": False})
        self.assertIn("- **Guardrails:** FAILED\n", result)
        self.assertIn("## Guardrail failures\n\n- None\n", result)

    def test_passing_guardrails_show_passed(self) -> None:
        result = render_cockpit_digest("run-3", HEALTHY_HEALTH, {"passed": True, "failures": []})
        self.assertIn("- **Guardrails:** PASSED\n", result)
        self.assertIn("## Guardrail failures\n\n- None\n", result)


class TestRunIdValidation(unittest.TestCase):
    def test_empty_run_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_cockpit_digest("", HEALTHY_HEALTH, PASSING_GUARDRAILS)

    def test_whitespace_run_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_cockpit_digest("   \t ", HEALTHY_HEALTH, PASSING_GUARDRAILS)

    def test_control_only_run_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_cockpit_digest("\n\n", HEALTHY_HEALTH, PASSING_GUARDRAILS)

    def test_non_string_run_id_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_cockpit_digest(42, HEALTHY_HEALTH, PASSING_GUARDRAILS)


class TestInputValidation(unittest.TestCase):
    def test_health_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_cockpit_digest("run-1", None, PASSING_GUARDRAILS)

    def test_guardrails_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_cockpit_digest("run-1", HEALTHY_HEALTH, ["passed"])

    def test_missing_health_status_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_cockpit_digest("run-1", {"utilization_pct": 10}, PASSING_GUARDRAILS)

    def test_blank_health_status_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_cockpit_digest("run-1", {"status": " ", "utilization_pct": 10}, PASSING_GUARDRAILS)

    def test_missing_utilization_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_cockpit_digest("run-1", {"status": "healthy"}, PASSING_GUARDRAILS)

    def test_utilization_out_of_range_rejected(self) -> None:
        for value in (-0.1, 100.1, float("nan"), float("inf")):
            health = {"status": "healthy", "utilization_pct": value}
            with self.assertRaises(ValueError):
                render_cockpit_digest("run-1", health, PASSING_GUARDRAILS)

    def test_utilization_boolean_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_cockpit_digest("run-1", {"status": "healthy", "utilization_pct": True}, PASSING_GUARDRAILS)

    def test_utilization_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_cockpit_digest("run-1", {"status": "healthy", "utilization_pct": "50"}, PASSING_GUARDRAILS)

    def test_missing_guardrails_passed_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_cockpit_digest("run-1", HEALTHY_HEALTH, {"failures": []})

    def test_non_boolean_guardrails_passed_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_cockpit_digest("run-1", HEALTHY_HEALTH, {"passed": "yes"})

    def test_events_must_be_list_of_strings(self) -> None:
        health = {"status": "healthy", "utilization_pct": 10, "events": "not-a-list"}
        with self.assertRaises(TypeError):
            render_cockpit_digest("run-1", health, PASSING_GUARDRAILS)
        health = {"status": "healthy", "utilization_pct": 10, "events": [1]}
        with self.assertRaises(TypeError):
            render_cockpit_digest("run-1", health, PASSING_GUARDRAILS)

    def test_blank_event_rejected(self) -> None:
        health = {"status": "healthy", "utilization_pct": 10, "events": ["  "]}
        with self.assertRaises(ValueError):
            render_cockpit_digest("run-1", health, PASSING_GUARDRAILS)

    def test_failures_must_be_list_of_strings(self) -> None:
        with self.assertRaises(TypeError):
            render_cockpit_digest("run-1", HEALTHY_HEALTH, {"passed": False, "failures": "x"})

    def test_control_characters_in_event_are_flattened(self) -> None:
        health = {"status": "healthy", "utilization_pct": 10, "events": ["line one\nline two"]}
        result = render_cockpit_digest("run-1", health, PASSING_GUARDRAILS)
        self.assertIn("- line one line two\n", result)


if __name__ == "__main__":
    unittest.main()
