import unittest

from repo_ready.d28d_retry_policy_145 import (
    NEVER,
    REASON_ALLOWED,
    REASON_DEADLINE,
    REASON_FORBIDDEN,
    REASON_MAX_ATTEMPTS,
    REASON_NON_IDEMPOTENT,
    REASON_NO_RULE,
    RETRY,
    RETRY_IF_IDEMPOTENT,
    RetryDecision,
    RetryPolicy,
    RetryRequest,
    RetryRule,
    evaluate_retries,
    evaluate_retry,
)

STANDARD_RULES = (
    RetryRule(500, 599, RETRY_IF_IDEMPOTENT),
    RetryRule(429, 429, RETRY),
    RetryRule(400, 428, NEVER),
    RetryRule(430, 499, NEVER),
)


def make_policy(**kwargs) -> RetryPolicy:
    params = {"rules": STANDARD_RULES, "max_attempts": 3, "min_budget_seconds": 1.0}
    params.update(kwargs)
    return RetryPolicy(**params)


def make_request(**kwargs) -> RetryRequest:
    params = {"status_code": 503, "idempotent": True, "attempt": 1,
              "remaining_budget_seconds": 10.0}
    params.update(kwargs)
    return RetryRequest(**params)


class TestRetryRule(unittest.TestCase):
    def test_valid_rule(self) -> None:
        rule = RetryRule(500, 599, RETRY)
        self.assertTrue(rule.matches(500))
        self.assertTrue(rule.matches(599))
        self.assertFalse(rule.matches(499))

    def test_rejects_bad_status_types(self) -> None:
        for value in (True, 500.0, "500", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    RetryRule(value, 599, RETRY)
                with self.assertRaises(TypeError):
                    RetryRule(500, value, RETRY)

    def test_rejects_out_of_range_status(self) -> None:
        for low, high in ((99, 200), (200, 600), (-1, 200)):
            with self.subTest(low=low, high=high):
                with self.assertRaises(ValueError):
                    RetryRule(low, high, RETRY)

    def test_rejects_inverted_range(self) -> None:
        with self.assertRaises(ValueError):
            RetryRule(502, 500, RETRY)

    def test_rejects_bad_action(self) -> None:
        for action in ("", "RETRY", "sometimes", None, 1, ["retry"]):
            with self.subTest(action=action):
                with self.assertRaises((TypeError, ValueError)):
                    RetryRule(500, 599, action)


class TestRetryPolicy(unittest.TestCase):
    def test_rules_sorted_deterministically(self) -> None:
        forward = RetryPolicy(rules=STANDARD_RULES)
        backward = RetryPolicy(rules=tuple(reversed(STANDARD_RULES)))
        self.assertEqual(forward.rules, backward.rules)
        self.assertEqual([r.status_min for r in forward.rules], [400, 429, 430, 500])

    def test_accepts_list_and_empty_rules(self) -> None:
        self.assertEqual(RetryPolicy(rules=list(STANDARD_RULES)).rules[0].status_min, 400)
        self.assertEqual(RetryPolicy(rules=()).rules, ())

    def test_rejects_overlapping_rules(self) -> None:
        with self.assertRaises(ValueError):
            RetryPolicy(rules=(RetryRule(500, 503, RETRY), RetryRule(503, 510, NEVER)))

    def test_adjacent_rules_are_not_overlapping(self) -> None:
        RetryPolicy(rules=(RetryRule(500, 502, RETRY), RetryRule(503, 510, NEVER)))

    def test_rejects_non_rule_members(self) -> None:
        with self.assertRaises(TypeError):
            RetryPolicy(rules=(("500", "599", RETRY),))
        with self.assertRaises(TypeError):
            RetryPolicy(rules=STANDARD_RULES[0])
        with self.assertRaises(TypeError):
            RetryPolicy(rules=None)

    def test_rejects_bad_max_attempts(self) -> None:
        for value in (0, -1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    RetryPolicy(max_attempts=value)
        for value in (True, 2.0, "3", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    RetryPolicy(max_attempts=value)

    def test_rejects_bad_budget(self) -> None:
        for value in (-0.1, float("nan"), float("inf"), 10 ** 400):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    RetryPolicy(min_budget_seconds=value)
        for value in (True, "1", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    RetryPolicy(min_budget_seconds=value)

    def test_integer_budget_accepted(self) -> None:
        self.assertEqual(RetryPolicy(min_budget_seconds=2).min_budget_seconds, 2.0)


class TestRetryRequest(unittest.TestCase):
    def test_valid_request(self) -> None:
        request = make_request()
        self.assertEqual(request.status_code, 503)

    def test_rejects_bad_status(self) -> None:
        with self.assertRaises(TypeError):
            make_request(status_code="503")
        with self.assertRaises(TypeError):
            make_request(status_code=True)
        with self.assertRaises(ValueError):
            make_request(status_code=600)

    def test_rejects_non_bool_idempotent(self) -> None:
        for value in (1, 0, None, "yes", []):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    make_request(idempotent=value)

    def test_rejects_bad_attempt(self) -> None:
        with self.assertRaises(ValueError):
            make_request(attempt=0)
        with self.assertRaises(TypeError):
            make_request(attempt=1.0)
        with self.assertRaises(TypeError):
            make_request(attempt=False)

    def test_rejects_bad_budget(self) -> None:
        with self.assertRaises(ValueError):
            make_request(remaining_budget_seconds=-1)
        with self.assertRaises(ValueError):
            make_request(remaining_budget_seconds=float("nan"))
        with self.assertRaises(ValueError):
            make_request(remaining_budget_seconds=10 ** 400)
        with self.assertRaises(TypeError):
            make_request(remaining_budget_seconds=None)
        with self.assertRaises(TypeError):
            make_request(remaining_budget_seconds=True)

    def test_zero_budget_is_valid(self) -> None:
        self.assertEqual(make_request(remaining_budget_seconds=0).remaining_budget_seconds, 0.0)


class TestEvaluateRetry(unittest.TestCase):
    def test_idempotent_server_error_retried(self) -> None:
        decision = evaluate_retry(make_policy(), make_request(status_code=503))
        self.assertEqual(decision.retry, True)
        self.assertEqual(decision.reason, REASON_ALLOWED)
        self.assertEqual(decision.rule, RetryRule(500, 599, RETRY_IF_IDEMPOTENT))

    def test_non_idempotent_server_error_not_retried(self) -> None:
        decision = evaluate_retry(make_policy(), make_request(idempotent=False))
        self.assertEqual(decision, RetryDecision(False, REASON_NON_IDEMPOTENT,
                                                 RetryRule(500, 599, RETRY_IF_IDEMPOTENT)))

    def test_retry_rule_ignores_idempotency(self) -> None:
        decision = evaluate_retry(make_policy(), make_request(status_code=429, idempotent=False))
        self.assertTrue(decision.retry)
        self.assertEqual(decision.reason, REASON_ALLOWED)

    def test_never_rule_forbids_retry(self) -> None:
        decision = evaluate_retry(make_policy(), make_request(status_code=404))
        self.assertFalse(decision.retry)
        self.assertEqual(decision.reason, REASON_FORBIDDEN)

    def test_no_matching_rule(self) -> None:
        decision = evaluate_retry(make_policy(), make_request(status_code=200))
        self.assertEqual(decision, RetryDecision(False, REASON_NO_RULE, None))

    def test_empty_policy_never_retries(self) -> None:
        decision = evaluate_retry(RetryPolicy(), make_request(status_code=503))
        self.assertEqual(decision.reason, REASON_NO_RULE)

    def test_max_attempts_boundary(self) -> None:
        policy = make_policy(max_attempts=3)
        self.assertTrue(evaluate_retry(policy, make_request(attempt=2)).retry)
        decision = evaluate_retry(policy, make_request(attempt=3))
        self.assertEqual(decision.reason, REASON_MAX_ATTEMPTS)
        self.assertIsNone(decision.rule)

    def test_max_attempts_checked_before_rules(self) -> None:
        decision = evaluate_retry(make_policy(max_attempts=1), make_request(status_code=404))
        self.assertEqual(decision.reason, REASON_MAX_ATTEMPTS)

    def test_deadline_boundary(self) -> None:
        policy = make_policy(min_budget_seconds=1.0)
        self.assertTrue(evaluate_retry(policy, make_request(remaining_budget_seconds=1.0)).retry)
        decision = evaluate_retry(policy, make_request(remaining_budget_seconds=0.999))
        self.assertEqual(decision.reason, REASON_DEADLINE)
        self.assertEqual(decision.rule, RetryRule(500, 599, RETRY_IF_IDEMPOTENT))

    def test_zero_min_budget_allows_zero_remaining(self) -> None:
        policy = make_policy(min_budget_seconds=0)
        self.assertTrue(evaluate_retry(policy, make_request(remaining_budget_seconds=0)).retry)

    def test_status_range_boundaries(self) -> None:
        policy = make_policy()
        self.assertEqual(evaluate_retry(policy, make_request(status_code=500)).reason,
                         REASON_ALLOWED)
        self.assertEqual(evaluate_retry(policy, make_request(status_code=599)).reason,
                         REASON_ALLOWED)
        self.assertEqual(evaluate_retry(policy, make_request(status_code=499)).reason,
                         REASON_FORBIDDEN)
        self.assertEqual(evaluate_retry(policy, make_request(status_code=428)).reason,
                         REASON_FORBIDDEN)
        self.assertEqual(evaluate_retry(policy, make_request(status_code=429)).reason,
                         REASON_ALLOWED)

    def test_rejects_wrong_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry({"rules": ()}, make_request())
        with self.assertRaises(TypeError):
            evaluate_retry(make_policy(), {"status_code": 503})


class TestEvaluateRetries(unittest.TestCase):
    def test_empty_input_gives_empty_output(self) -> None:
        self.assertEqual(evaluate_retries(make_policy(), []), ())
        self.assertEqual(evaluate_retries(make_policy(), ()), ())

    def test_preserves_input_order(self) -> None:
        requests = [make_request(status_code=404), make_request(status_code=503),
                    make_request(status_code=429)]
        decisions = evaluate_retries(make_policy(), requests)
        self.assertEqual([d.reason for d in decisions],
                         [REASON_FORBIDDEN, REASON_ALLOWED, REASON_ALLOWED])

    def test_malformed_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retries(make_policy(), [make_request(), {"status_code": 503}])
        with self.assertRaises(TypeError):
            evaluate_retries(make_policy(), [None])

    def test_rejects_non_sequence_and_bad_policy(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retries(make_policy(), make_request())
        with self.assertRaises(TypeError):
            evaluate_retries(None, [make_request()])


if __name__ == "__main__":
    unittest.main()
