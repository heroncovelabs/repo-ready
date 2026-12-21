import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.ops_tools_deploy_window_guard import (
    APPROVED,
    AT_LEAST,
    AT_MOST,
    BLOCKED,
    DeploymentRequest,
    FreezeWindow,
    HealthGate,
    evaluate_deployment,
)

UTC = timezone.utc


def _at(day: int, hour: int) -> datetime:
    return datetime(2026, 12, day, hour, 0, tzinfo=UTC)


def _request(day: int = 10, hour: int = 9, hours: int = 1, emergency: bool = False) -> DeploymentRequest:
    return DeploymentRequest(
        service="public repo api",
        scheduled_at=_at(day, hour),
        duration=timedelta(hours=hours),
        emergency=emergency,
    )


HOLIDAY = FreezeWindow("holiday-freeze", _at(20, 0), _at(27, 0))
AUDIT = FreezeWindow("audit-freeze", _at(15, 0), _at(16, 0), allow_emergency=True)
HEALTHY = [
    HealthGate("error-rate", 0.002, 0.01, AT_MOST),
    HealthGate("availability", 0.9995, 0.999, AT_LEAST),
]


class TestEvaluateDeployment(unittest.TestCase):
    def test_approved_outside_windows_with_healthy_gates(self) -> None:
        decision = evaluate_deployment(_request(), [HOLIDAY, AUDIT], HEALTHY)
        self.assertEqual(decision.verdict, APPROVED)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.service, "public repo api")
        self.assertEqual(decision.blocking_windows, ())
        self.assertEqual(decision.failing_gates, ())
        self.assertEqual(decision.reasons, ())

    def test_blocked_inside_freeze_window(self) -> None:
        decision = evaluate_deployment(_request(day=22), [HOLIDAY], HEALTHY)
        self.assertEqual(decision.verdict, BLOCKED)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.blocking_windows, ("holiday-freeze",))
        self.assertIn("holiday-freeze", decision.reasons[0])

    def test_deployment_running_into_window_is_blocked(self) -> None:
        decision = evaluate_deployment(_request(day=19, hour=23, hours=2), [HOLIDAY], HEALTHY)
        self.assertEqual(decision.blocking_windows, ("holiday-freeze",))

    def test_window_boundaries_are_half_open(self) -> None:
        ending_at_start = evaluate_deployment(_request(day=19, hour=23, hours=1), [HOLIDAY], HEALTHY)
        starting_at_end = evaluate_deployment(_request(day=27, hour=0), [HOLIDAY], HEALTHY)
        self.assertEqual(ending_at_start.verdict, APPROVED)
        self.assertEqual(starting_at_end.verdict, APPROVED)

    def test_emergency_waives_only_permitting_windows(self) -> None:
        decision = evaluate_deployment(_request(day=15, emergency=True), [AUDIT], HEALTHY)
        self.assertEqual(decision.verdict, APPROVED)
        self.assertEqual(decision.waived_windows, ("audit-freeze",))
        self.assertIn("waived", decision.reasons[0])

        strict = evaluate_deployment(_request(day=22, emergency=True), [HOLIDAY], HEALTHY)
        self.assertEqual(strict.verdict, BLOCKED)
        self.assertEqual(strict.blocking_windows, ("holiday-freeze",))

    def test_non_emergency_not_waived(self) -> None:
        decision = evaluate_deployment(_request(day=15), [AUDIT], HEALTHY)
        self.assertEqual(decision.blocking_windows, ("audit-freeze",))
        self.assertEqual(decision.waived_windows, ())

    def test_failing_gates_block_even_for_emergency(self) -> None:
        gates = [
            HealthGate("error-rate", 0.05, 0.01, AT_MOST),
            HealthGate("availability", 0.95, 0.999, AT_LEAST),
        ]
        decision = evaluate_deployment(_request(emergency=True), [], gates)
        self.assertEqual(decision.verdict, BLOCKED)
        self.assertEqual(decision.failing_gates, ("availability", "error-rate"))
        self.assertIn("must be >= 0.999", decision.reasons[0])
        self.assertIn("must be <= 0.01", decision.reasons[1])

    def test_gate_exactly_at_limit_passes(self) -> None:
        gates = [HealthGate("p99-latency-ms", 250, 250), HealthGate("availability", 0.999, 0.999, AT_LEAST)]
        self.assertEqual(evaluate_deployment(_request(), [], gates).verdict, APPROVED)

    def test_no_gates_fails_closed(self) -> None:
        decision = evaluate_deployment(_request(), [], [])
        self.assertEqual(decision.verdict, BLOCKED)
        self.assertEqual(decision.failing_gates, ())
        self.assertIn("no health gates", decision.reasons[0])

    def test_window_and_gate_reasons_combined_and_sorted(self) -> None:
        late = FreezeWindow("a-freeze", _at(21, 0), _at(23, 0))
        gates = [HealthGate("z-gate", 2, 1), HealthGate("b-gate", 2, 1)]
        decision = evaluate_deployment(_request(day=22), [HOLIDAY, late], gates)
        self.assertEqual(decision.blocking_windows, ("a-freeze", "holiday-freeze"))
        self.assertEqual(decision.failing_gates, ("b-gate", "z-gate"))
        self.assertEqual(len(decision.reasons), 4)

    def test_deterministic_regardless_of_input_order(self) -> None:
        first = evaluate_deployment(_request(day=15), [HOLIDAY, AUDIT], list(HEALTHY))
        second = evaluate_deployment(_request(day=15), [AUDIT, HOLIDAY], list(reversed(HEALTHY)))
        self.assertEqual(first, second)

    def test_accepts_generators_and_other_timezones(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        request = DeploymentRequest("private repo worker", datetime(2026, 12, 20, 1, 0, tzinfo=plus_two), timedelta(minutes=30))
        decision = evaluate_deployment(request, (w for w in [HOLIDAY]), (g for g in HEALTHY))
        # 01:00+02:00 is 23:00 UTC on the 19th, so it ends before the freeze.
        self.assertEqual(decision.verdict, APPROVED)
        self.assertEqual(decision.service, "private repo worker")


class TestInvalidInput(unittest.TestCase):
    def test_request_validation(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_deployment("deploy", [], HEALTHY)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DeploymentRequest("  ", _at(1, 0), timedelta(hours=1))
        with self.assertRaises(TypeError):
            DeploymentRequest(None, _at(1, 0), timedelta(hours=1))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DeploymentRequest("svc", datetime(2026, 12, 1), timedelta(hours=1))
        with self.assertRaises(TypeError):
            DeploymentRequest("svc", "2026-12-01", timedelta(hours=1))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DeploymentRequest("svc", _at(1, 0), timedelta(0))
        with self.assertRaises(TypeError):
            DeploymentRequest("svc", _at(1, 0), 3600)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DeploymentRequest("svc", _at(1, 0), timedelta(hours=1), emergency="yes")  # type: ignore[arg-type]

    def test_window_validation(self) -> None:
        with self.assertRaises(ValueError):
            FreezeWindow("w", _at(2, 0), _at(1, 0))
        with self.assertRaises(ValueError):
            FreezeWindow("w", _at(1, 0), _at(1, 0))
        with self.assertRaises(ValueError):
            FreezeWindow("w", datetime(2026, 12, 1), _at(2, 0))
        with self.assertRaises(TypeError):
            FreezeWindow("w", _at(1, 0), _at(2, 0), allow_emergency=1)  # type: ignore[arg-type]

    def test_gate_validation(self) -> None:
        with self.assertRaises(ValueError):
            HealthGate("g", 1, 1, "between")
        with self.assertRaises(TypeError):
            HealthGate("g", 1, 1, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            HealthGate("g", True, 1)
        with self.assertRaises(TypeError):
            HealthGate("g", "1", 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            HealthGate("g", float("nan"), 1)
        with self.assertRaises(ValueError):
            HealthGate("g", 1, float("inf"))
        self.assertEqual(HealthGate(" g ", 1, 1, " AT_LEAST ").comparison, AT_LEAST)

    def test_collection_validation(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_deployment(_request(), "holiday", HEALTHY)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_deployment(_request(), [HOLIDAY], [HOLIDAY])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            evaluate_deployment(_request(), [HOLIDAY, HOLIDAY], HEALTHY)
        with self.assertRaises(ValueError):
            evaluate_deployment(_request(), [], [HEALTHY[0], HEALTHY[0]])


if __name__ == "__main__":
    unittest.main()
