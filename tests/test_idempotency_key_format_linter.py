import unittest

from repo_ready.idempotency_key_format_linter import (
    DEFAULT_MAX_LENGTH,
    RULES,
    IdempotencyKeyFinding,
    lintIdempotencyKeys,
)

RANDOM_UUID = "3f2b8c1e-9d4a-4f6b-8a2c-1e5d7b9f0a3c"
TIME_UUID = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
NAME_UUID = "886313e1-3b8a-5372-9b90-0c9aee199e5d"


def write(key: str, operation: str = "ledger.credit", retryable: bool = True) -> dict:
    return {"operation": operation, "key": key, "retryable": retryable}


def rules(writes: list) -> list[tuple[int, str]]:
    return [(f.index, f.rule) for f in lintIdempotencyKeys(writes)]


class TestWellFormedKeys(unittest.TestCase):
    def test_namespaced_deterministic_keys_pass(self) -> None:
        writes = [
            write("ledger:public-repo:order-1042:credit"),
            write("ledger.payout:private_repo:batch.7:line-3", operation="ledger.payout"),
            write(f"ledger:graded:{NAME_UUID}", operation="ledger.graded"),
        ]
        self.assertEqual(lintIdempotencyKeys(writes), [])

    def test_empty_input_has_no_findings(self) -> None:
        self.assertEqual(lintIdempotencyKeys([]), [])
        self.assertEqual(lintIdempotencyKeys(iter(())), [])

    def test_retryable_defaults_to_true(self) -> None:
        findings = lintIdempotencyKeys([{"operation": "ledger.credit", "key": f"ledger:{RANDOM_UUID}"}])
        self.assertEqual([f.rule for f in findings], ["random_uuid"])


class TestFormatRules(unittest.TestCase):
    def test_empty_key_skips_other_rules(self) -> None:
        self.assertEqual(rules([write(""), write("   ")]), [(0, "empty_key"), (1, "empty_key")])

    def test_key_too_long(self) -> None:
        key = "ledger:" + "a" * DEFAULT_MAX_LENGTH
        self.assertEqual(rules([write(key)]), [(0, "key_too_long")])

    def test_custom_max_length(self) -> None:
        findings = lintIdempotencyKeys([write("ledger:abcdef")], max_length=8)
        self.assertEqual([f.rule for f in findings], ["key_too_long"])
        self.assertIn("13 characters", findings[0].message)
        self.assertEqual(lintIdempotencyKeys([write("ledger:abcdef")], max_length=13), [])

    def test_invalid_characters_are_listed_once_sorted(self) -> None:
        findings = lintIdempotencyKeys([write("ledger:order 1/2 3")])
        self.assertEqual([f.rule for f in findings], ["invalid_characters"])
        self.assertIn("' /'", findings[0].message)

    def test_missing_namespace(self) -> None:
        self.assertEqual(
            rules([write("order-1042"), write(":order-1042")]),
            [(0, "missing_namespace"), (1, "missing_namespace")],
        )

    def test_invalid_namespace(self) -> None:
        self.assertEqual(
            rules([write("Ledger:1"), write("ledger..x:1"), write("1ledger:1"), write("ledger-x:1")]),
            [(index, "invalid_namespace") for index in range(4)],
        )

    def test_empty_segment(self) -> None:
        self.assertEqual(
            rules([write("ledger:"), write("ledger::1"), write("ledger:1:")]),
            [(0, "empty_segment"), (1, "empty_segment"), (2, "empty_segment")],
        )

    def test_multiple_rules_on_one_key_follow_rule_order(self) -> None:
        self.assertEqual(
            rules([write("Bad Ns::x")]),
            [(0, "invalid_characters"), (0, "invalid_namespace"), (0, "empty_segment")],
        )


class TestRetryRules(unittest.TestCase):
    def test_random_and_time_based_uuids_are_errors(self) -> None:
        findings = lintIdempotencyKeys([write(f"ledger:{RANDOM_UUID}"), write(f"ledger:{TIME_UUID.upper()}")])
        self.assertEqual(
            [(f.index, f.rule, f.severity) for f in findings],
            [(0, "random_uuid", "error"), (1, "random_uuid", "error")],
        )
        self.assertIn("version 4", findings[0].message)
        self.assertIn("version 1", findings[1].message)

    def test_uuid_inside_segment_is_detected(self) -> None:
        self.assertEqual(rules([write(f"ledger:req-{RANDOM_UUID}-a")]), [(0, "random_uuid")])

    def test_name_based_uuid_is_allowed(self) -> None:
        self.assertEqual(lintIdempotencyKeys([write(f"ledger:{NAME_UUID}")]), [])

    def test_longer_hex_runs_are_not_uuids(self) -> None:
        self.assertEqual(lintIdempotencyKeys([write("ledger:sha256-" + "ab" * 32)]), [])

    def test_timestamps_are_warnings(self) -> None:
        findings = lintIdempotencyKeys(
            [
                write("ledger:order-1:1766275200"),
                write("ledger:order-1:1766275200000", operation="ledger.debit"),
                write("ledger:order-2:2026-12-21T10-00-00", operation="ledger.fee"),
            ]
        )
        self.assertEqual(
            [(f.index, f.rule, f.severity) for f in findings],
            [
                (0, "timestamp_component", "warning"),
                (1, "timestamp_component", "warning"),
                (2, "timestamp_component", "warning"),
            ],
        )

    def test_business_dates_and_short_numbers_are_not_timestamps(self) -> None:
        self.assertEqual(lintIdempotencyKeys([write("ledger:settle:2026-12-21:12345")]), [])

    def test_non_retryable_writes_skip_retry_rules(self) -> None:
        writes = [write(f"ledger:{RANDOM_UUID}:1766275200", retryable=False)]
        self.assertEqual(lintIdempotencyKeys(writes), [])

    def test_non_retryable_writes_still_check_format(self) -> None:
        self.assertEqual(rules([write("no-namespace", retryable=False)]), [(0, "missing_namespace")])


class TestCollisions(unittest.TestCase):
    def test_same_key_for_different_operations_collides(self) -> None:
        findings = lintIdempotencyKeys(
            [write("ledger:order-1"), write("ledger:order-1", operation="ledger.debit")]
        )
        self.assertEqual([(f.index, f.rule) for f in findings], [(1, "key_collision")])
        self.assertIn("write 0", findings[0].message)
        self.assertIn("'ledger.credit'", findings[0].message)

    def test_retry_of_same_operation_is_not_a_collision(self) -> None:
        self.assertEqual(lintIdempotencyKeys([write("ledger:order-1"), write("ledger:order-1")]), [])

    def test_collision_points_at_first_use(self) -> None:
        findings = lintIdempotencyKeys(
            [
                write("ledger:x"),
                write("ledger:x", operation="ledger.debit"),
                write("ledger:x", operation="ledger.fee"),
            ]
        )
        self.assertEqual(
            [f.message for f in findings],
            [
                "key already used by write 0 for operation 'ledger.credit'",
                "key already used by write 0 for operation 'ledger.credit'",
            ],
        )

    def test_shared_random_uuid_reports_both_rules(self) -> None:
        key = f"ledger:{RANDOM_UUID}"
        self.assertEqual(
            rules([write(key), write(key, operation="ledger.debit")]),
            [(0, "random_uuid"), (1, "random_uuid"), (1, "key_collision")],
        )

    def test_empty_keys_never_collide(self) -> None:
        self.assertEqual(
            rules([write(""), write("", operation="ledger.debit")]),
            [(0, "empty_key"), (1, "empty_key")],
        )

    def test_operation_whitespace_is_ignored(self) -> None:
        writes = [write("ledger:x"), write("ledger:x", operation=" ledger.credit ")]
        self.assertEqual(lintIdempotencyKeys(writes), [])


class TestOutput(unittest.TestCase):
    def test_finding_fields_and_to_dict(self) -> None:
        finding = lintIdempotencyKeys([write("Ledger:1", operation="graded.payout")])[0]
        self.assertIsInstance(finding, IdempotencyKeyFinding)
        self.assertEqual(
            finding.to_dict(),
            {
                "index": 0,
                "operation": "graded.payout",
                "key": "Ledger:1",
                "rule": "invalid_namespace",
                "severity": "error",
                "message": "namespace 'Ledger' is not lowercase dotted words",
            },
        )

    def test_rules_are_unique(self) -> None:
        self.assertEqual(len(RULES), len(set(RULES)))

    def test_results_are_deterministic(self) -> None:
        writes = [write(f"Bad:{RANDOM_UUID}"), write("x"), write("ledger:1766275200", operation="b")]
        self.assertEqual(lintIdempotencyKeys(writes), lintIdempotencyKeys(list(writes)))


class TestInvalidInput(unittest.TestCase):
    def test_writes_must_be_iterable_of_mappings(self) -> None:
        for bad in (None, 5, "ledger:x", b"ledger:x", {"operation": "a", "key": "b"}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                lintIdempotencyKeys(bad)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lintIdempotencyKeys(["ledger:x"])  # type: ignore[list-item]

    def test_operation_must_be_non_empty_str(self) -> None:
        for operation in (None, "", "  ", 3):
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                lintIdempotencyKeys([{"operation": operation, "key": "ledger:x"}])

    def test_key_must_be_str(self) -> None:
        for key in (None, 1, b"ledger:x"):
            with self.subTest(key=key), self.assertRaises(TypeError):
                lintIdempotencyKeys([{"operation": "ledger.credit", "key": key}])

    def test_retryable_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            lintIdempotencyKeys([write("ledger:x", retryable="yes")])  # type: ignore[arg-type]

    def test_max_length_validation(self) -> None:
        for bad in (True, 1.5, "10"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                lintIdempotencyKeys([], max_length=bad)  # type: ignore[arg-type]
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                lintIdempotencyKeys([], max_length=bad)


if __name__ == "__main__":
    unittest.main()
