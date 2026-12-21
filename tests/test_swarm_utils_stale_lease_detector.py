import itertools
import json
import unittest

from repo_ready.swarm_utils_stale_lease_detector import (
    LeasePolicy,
    LeaseStatus,
    StaleLeaseError,
    TaskLease,
    assess_lease,
    detect_stale_leases,
)


def lease(task_id="public-repo-lint", *, holder="worker-1", acquired=100.0,
          heartbeat=100.0, ttl=30.0, attempt=1):
    return TaskLease(
        task_id=task_id,
        holder=holder,
        acquired_at=acquired,
        last_heartbeat=heartbeat,
        ttl_s=ttl,
        attempt=attempt,
    )


class TestTaskLeaseValidation(unittest.TestCase):
    def test_accepts_valid_lease(self) -> None:
        item = lease(acquired=0, heartbeat=5, ttl=1, attempt=2)
        self.assertEqual(item.attempt, 2)

    def test_rejects_invalid_task_id(self) -> None:
        for task_id in ("", "   ", None, 7):
            with self.subTest(task_id=task_id), self.assertRaises(StaleLeaseError):
                lease(task_id)

    def test_rejects_invalid_holder(self) -> None:
        for holder in ("", " ", None, 1):
            with self.subTest(holder=holder), self.assertRaisesRegex(StaleLeaseError, "holder"):
                lease(holder=holder)

    def test_rejects_invalid_timestamps(self) -> None:
        for bad in (-1, float("nan"), float("inf"), True, "100", None):
            with self.subTest(field="acquired", value=bad), self.assertRaises(StaleLeaseError):
                lease(acquired=bad)
            with self.subTest(field="heartbeat", value=bad), self.assertRaises(StaleLeaseError):
                lease(heartbeat=bad)

    def test_rejects_heartbeat_before_acquisition(self) -> None:
        with self.assertRaisesRegex(StaleLeaseError, "precedes acquired_at"):
            lease(acquired=100, heartbeat=99)

    def test_rejects_non_positive_ttl(self) -> None:
        for ttl in (0, 0.0, -5, float("inf"), False):
            with self.subTest(ttl=ttl), self.assertRaisesRegex(StaleLeaseError, "ttl_s"):
                lease(ttl=ttl)

    def test_rejects_invalid_attempt(self) -> None:
        for attempt in (0, -1, 1.0, True, "1"):
            with self.subTest(attempt=attempt), self.assertRaisesRegex(StaleLeaseError, "attempt"):
                lease(attempt=attempt)


class TestLeasePolicyValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = LeasePolicy()
        self.assertEqual((policy.grace_s, policy.max_attempts, policy.skew_tolerance_s), (0.0, 3, 0.0))

    def test_rejects_invalid_values(self) -> None:
        cases = [
            {"grace_s": -1},
            {"grace_s": float("nan")},
            {"skew_tolerance_s": -0.5},
            {"skew_tolerance_s": True},
            {"max_attempts": 0},
            {"max_attempts": 2.0},
            {"max_attempts": True},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(StaleLeaseError):
                LeasePolicy(**kwargs)


class TestAssessLease(unittest.TestCase):
    def test_active_before_deadline(self) -> None:
        result = assess_lease(lease(), now=120.0)
        self.assertIs(result.status, LeaseStatus.ACTIVE)
        self.assertFalse(result.requeue_eligible)
        self.assertEqual(result.idle_s, 20.0)
        self.assertEqual(result.deadline, 130.0)

    def test_deadline_boundary_is_still_active(self) -> None:
        self.assertIs(assess_lease(lease(), now=130.0).status, LeaseStatus.ACTIVE)
        self.assertIs(assess_lease(lease(), now=130.5).status, LeaseStatus.STALE)

    def test_stale_lease_is_requeue_eligible(self) -> None:
        result = assess_lease(lease(attempt=2), now=200.0)
        self.assertIs(result.status, LeaseStatus.STALE)
        self.assertTrue(result.requeue_eligible)
        self.assertEqual(result.idle_s, 100.0)
        self.assertIn("safe to requeue", result.reason)

    def test_grace_extends_deadline(self) -> None:
        policy = LeasePolicy(grace_s=15)
        result = assess_lease(lease(), now=140.0, policy=policy)
        self.assertIs(result.status, LeaseStatus.ACTIVE)
        self.assertEqual(result.deadline, 145.0)
        self.assertIs(assess_lease(lease(), now=145.1, policy=policy).status, LeaseStatus.STALE)

    def test_exhausted_when_attempts_used_up(self) -> None:
        policy = LeasePolicy(max_attempts=3)
        result = assess_lease(lease(attempt=3), now=500.0, policy=policy)
        self.assertIs(result.status, LeaseStatus.EXHAUSTED)
        self.assertFalse(result.requeue_eligible)
        self.assertIn("not requeued", result.reason)

    def test_single_attempt_policy_never_requeues(self) -> None:
        result = assess_lease(lease(), now=500.0, policy=LeasePolicy(max_attempts=1))
        self.assertIs(result.status, LeaseStatus.EXHAUSTED)

    def test_future_heartbeat_beyond_tolerance_is_clock_skew(self) -> None:
        item = lease(acquired=100, heartbeat=110)
        result = assess_lease(item, now=105.0)
        self.assertIs(result.status, LeaseStatus.CLOCK_SKEW)
        self.assertFalse(result.requeue_eligible)
        self.assertEqual(result.idle_s, -5.0)

    def test_future_heartbeat_within_tolerance_is_active(self) -> None:
        item = lease(acquired=100, heartbeat=110)
        result = assess_lease(item, now=105.0, policy=LeasePolicy(skew_tolerance_s=5))
        self.assertIs(result.status, LeaseStatus.ACTIVE)

    def test_rejects_invalid_now(self) -> None:
        for now in (-1, float("nan"), float("inf"), None, "200", True):
            with self.subTest(now=now), self.assertRaisesRegex(StaleLeaseError, "now"):
                assess_lease(lease(), now=now)

    def test_rejects_wrong_argument_types(self) -> None:
        with self.assertRaisesRegex(StaleLeaseError, "expected TaskLease"):
            assess_lease({"task_id": "x"}, now=1.0)
        with self.assertRaisesRegex(StaleLeaseError, "expected LeasePolicy"):
            assess_lease(lease(), now=1.0, policy={"grace_s": 1})

    def test_to_dict(self) -> None:
        result = assess_lease(lease("private-repo-build", attempt=2), now=200.0)
        self.assertEqual(
            result.to_dict(),
            {
                "attempt": 2,
                "deadline": 130.0,
                "holder": "worker-1",
                "idle_s": 100.0,
                "reason": result.reason,
                "requeue_eligible": True,
                "status": "stale",
                "task_id": "private-repo-build",
            },
        )


class TestDetectStaleLeases(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = LeasePolicy(grace_s=5, max_attempts=2, skew_tolerance_s=1)
        self.leases = [
            lease("public-repo-docs", heartbeat=190, ttl=30),
            lease("private-repo-tests", heartbeat=100, ttl=30),
            lease("graded-review", heartbeat=100, ttl=30, attempt=2),
            lease("public-repo-lint", acquired=150, heartbeat=210, ttl=30),
        ]

    def test_classifies_and_orders_by_task_id(self) -> None:
        report = detect_stale_leases(self.leases, now=200.0, policy=self.policy)
        self.assertEqual(
            [(item.task_id, item.status) for item in report.assessments],
            [
                ("graded-review", LeaseStatus.EXHAUSTED),
                ("private-repo-tests", LeaseStatus.STALE),
                ("public-repo-docs", LeaseStatus.ACTIVE),
                ("public-repo-lint", LeaseStatus.CLOCK_SKEW),
            ],
        )
        self.assertEqual(report.requeue_task_ids, ("private-repo-tests",))
        self.assertEqual(
            report.counts,
            {"active": 1, "stale": 1, "exhausted": 1, "clock_skew": 1},
        )
        self.assertEqual(
            [item.task_id for item in report.with_status(LeaseStatus.STALE)],
            ["private-repo-tests"],
        )

    def test_output_independent_of_input_order(self) -> None:
        expected = detect_stale_leases(self.leases, now=200.0, policy=self.policy)
        for perm in itertools.permutations(self.leases):
            with self.subTest(order=[item.task_id for item in perm]):
                self.assertEqual(detect_stale_leases(perm, now=200.0, policy=self.policy), expected)

    def test_to_dict_is_json_serializable_and_stable(self) -> None:
        report = detect_stale_leases(iter(self.leases), now=200.0, policy=self.policy)
        payload = report.to_dict()
        self.assertEqual(payload["requeue_task_ids"], ["private-repo-tests"])
        self.assertEqual(payload["now"], 200.0)
        self.assertEqual(len(payload["assessments"]), 4)
        text = json.dumps(payload, sort_keys=True)
        again = json.dumps(
            detect_stale_leases(reversed(self.leases), now=200.0, policy=self.policy).to_dict(),
            sort_keys=True,
        )
        self.assertEqual(text, again)

    def test_empty_batch(self) -> None:
        report = detect_stale_leases([], now=0)
        self.assertEqual(report.assessments, ())
        self.assertEqual(report.requeue_task_ids, ())
        self.assertEqual(set(report.counts.values()), {0})

    def test_rejects_duplicate_task_ids(self) -> None:
        with self.assertRaisesRegex(StaleLeaseError, "duplicate task id"):
            detect_stale_leases([lease("a"), lease("a", holder="worker-2")], now=200.0)

    def test_rejects_non_lease_items(self) -> None:
        with self.assertRaisesRegex(StaleLeaseError, "expected TaskLease"):
            detect_stale_leases([lease("a"), "b"], now=200.0)

    def test_rejects_invalid_now_and_policy(self) -> None:
        with self.assertRaisesRegex(StaleLeaseError, "now"):
            detect_stale_leases([lease()], now=float("nan"))
        with self.assertRaisesRegex(StaleLeaseError, "expected LeasePolicy"):
            detect_stale_leases([lease()], now=1.0, policy=5)


if __name__ == "__main__":
    unittest.main()
