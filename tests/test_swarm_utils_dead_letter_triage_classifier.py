import dataclasses
import json
import unittest

from repo_ready.swarm_utils_dead_letter_triage_classifier import (
    CATEGORIES,
    CONTRACT_MISMATCH,
    ERROR_CODES,
    SCOPE_REJECTION,
    STATUS_CODES,
    TIMEOUT,
    TRANSIENT_TRANSPORT,
    UNCLASSIFIED,
    DeadLetterError,
    DeadLetterItem,
    Triage,
    TriageReport,
    classify_item,
    classify_items,
)


def triage(**fields: object) -> Triage:
    return classify_item(DeadLetterItem("item-1", **fields))  # type: ignore[arg-type]


class TestSignals(unittest.TestCase):
    def test_every_error_code(self) -> None:
        for code, category in ERROR_CODES.items():
            with self.subTest(code=code):
                result = triage(error_code=code)
                self.assertEqual(result.category, category)
                self.assertEqual(result.evidence, f"error_code:{code}")

    def test_error_code_spelling_is_normalised(self) -> None:
        for code in ("SCOPE_REJECTED", " scope-rejected ", "Scope.Rejected", "scope rejected"):
            with self.subTest(code=code):
                self.assertEqual(triage(error_code=code).evidence, "error_code:scope_rejected")

    def test_every_status_code(self) -> None:
        for status, category in STATUS_CODES.items():
            with self.subTest(status=status):
                result = triage(status_code=status)
                self.assertEqual(result.category, category)
                self.assertEqual(result.evidence, f"status_code:{status}")

    def test_reason_phrases(self) -> None:
        cases = {
            SCOPE_REJECTION: (
                "Scope rejected for private repo",
                "write outside the allowed paths",
                "edit touched an immutable path",
                "403 Forbidden",
            ),
            CONTRACT_MISMATCH: (
                "Graded contract mismatch",
                "schema validation failed",
                "missing required field 'task_id'",
                "unsupported protocol version 9",
                "json.decoder.JSONDecodeError: Expecting value",
            ),
            TIMEOUT: (
                "read timed out",
                "TimeoutError",
                "gateway timeout",
                "deadline exceeded",
                "worker lease expired",
            ),
            TRANSIENT_TRANSPORT: (
                "Connection reset by peer",
                "ConnectionRefusedError: [Errno 111]",
                "BrokenPipeError",
                "Temporary failure in name resolution",
                "502 Bad Gateway",
            ),
        }
        for category, reasons in cases.items():
            for reason in reasons:
                with self.subTest(reason=reason):
                    self.assertEqual(triage(reason=reason).category, category)

    def test_wrapped_reason_still_matches(self) -> None:
        result = triage(reason="public repo clone failed: connection\n   reset")
        self.assertEqual(result.evidence, "reason:connection reset")

    def test_unrecognised_signals_are_unclassified(self) -> None:
        for fields in (
            {},
            {"reason": "something odd happened"},
            {"error_code": "E_UNKNOWN", "status_code": 500},
            {"status_code": 409},
        ):
            with self.subTest(fields=fields):
                result = triage(**fields)
                self.assertEqual(result, Triage("item-1", UNCLASSIFIED))
                self.assertFalse(result.retryable)

    def test_logged_timeout_setting_is_not_a_timeout(self) -> None:
        self.assertEqual(triage(reason="starting with timeout=30").category, UNCLASSIFIED)
        self.assertEqual(
            triage(reason="connection refused (timeout: 5s)").category, TRANSIENT_TRANSPORT
        )


class TestPrecedence(unittest.TestCase):
    def test_error_code_beats_status_and_reason(self) -> None:
        result = triage(error_code="timeout", status_code=403, reason="contract mismatch")
        self.assertEqual(result.category, TIMEOUT)

    def test_status_beats_reason(self) -> None:
        result = triage(status_code=403, reason="read timed out")
        self.assertEqual(result.category, SCOPE_REJECTION)

    def test_unknown_values_fall_through(self) -> None:
        self.assertEqual(
            triage(error_code="E42", status_code=503).category, TRANSIENT_TRANSPORT
        )
        self.assertEqual(
            triage(error_code="E42", status_code=500, reason="timed out").category, TIMEOUT
        )

    def test_reason_precedence(self) -> None:
        ordered = (
            (SCOPE_REJECTION, "permission denied"),
            (CONTRACT_MISMATCH, "schema mismatch"),
            (TIMEOUT, "timed out"),
            (TRANSIENT_TRANSPORT, "connection reset"),
        )
        for index, (category, phrase) in enumerate(ordered):
            # Later phrases come first in the text, so position cannot decide.
            reason = "; ".join(text for _, text in reversed(ordered[index:]))
            with self.subTest(phrase=phrase):
                self.assertEqual(triage(reason=reason).category, category)

    def test_only_timeout_and_transport_are_retryable(self) -> None:
        retryable = [c for c in CATEGORIES if Triage("x", c).retryable]
        self.assertEqual(retryable, [TIMEOUT, TRANSIENT_TRANSPORT])


class TestInvalidInput(unittest.TestCase):
    def test_bad_fields_raise(self) -> None:
        cases: tuple[dict[str, object], ...] = (
            {"item_id": ""},
            {"item_id": "   "},
            {"item_id": "a\nb"},
            {"item_id": 7},
            {"item_id": "a", "reason": None},
            {"item_id": "a", "error_code": 5},
            {"item_id": "a", "status_code": "503"},
            {"item_id": "a", "status_code": True},
            {"item_id": "a", "status_code": 99},
            {"item_id": "a", "status_code": 600},
        )
        for fields in cases:
            with self.subTest(fields=fields):
                with self.assertRaises(DeadLetterError):
                    DeadLetterItem(**fields)  # type: ignore[arg-type]

    def test_from_mapping(self) -> None:
        item = DeadLetterItem.from_mapping(
            {"item_id": "a", "reason": None, "status_code": 504, "attempts": 3}
        )
        self.assertEqual(item, DeadLetterItem("a", status_code=504))

    def test_from_mapping_rejects_bad_records(self) -> None:
        for record in (None, ["item_id"], {}, {"item_id": None}):
            with self.subTest(record=record):
                with self.assertRaises(DeadLetterError):
                    DeadLetterItem.from_mapping(record)  # type: ignore[arg-type]

    def test_non_items_raise(self) -> None:
        with self.assertRaises(DeadLetterError):
            classify_item({"item_id": "a"})  # type: ignore[arg-type]
        with self.assertRaises(DeadLetterError):
            classify_items(["a"])  # type: ignore[list-item]

    def test_duplicate_ids_raise(self) -> None:
        with self.assertRaisesRegex(DeadLetterError, "duplicate item id"):
            classify_items([DeadLetterItem("a"), DeadLetterItem("a", "timed out")])

    def test_item_and_result_are_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            DeadLetterItem("a").reason = "x"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            triage().category = TIMEOUT  # type: ignore[misc]


class TestReport(unittest.TestCase):
    ITEMS = (
        DeadLetterItem("b", error_code="scope_rejected"),
        DeadLetterItem("a", reason="read timed out while fetching token=hunter2"),
    )

    def test_order_independent(self) -> None:
        forward = classify_items(self.ITEMS)
        backward = classify_items(reversed(self.ITEMS))
        self.assertEqual(forward, backward)
        self.assertEqual(forward.to_json(), backward.to_json())
        self.assertEqual([r.item_id for r in forward.results], ["a", "b"])

    def test_json(self) -> None:
        data = json.loads(classify_items(self.ITEMS).to_json())
        self.assertEqual(data["signature"], "The Ormas team")
        self.assertEqual(data["counts"][TIMEOUT], 1)
        self.assertEqual(data["counts"][SCOPE_REJECTION], 1)
        self.assertEqual(data["counts"][CONTRACT_MISMATCH], 0)
        self.assertEqual(
            data["results"][0],
            {
                "category": TIMEOUT,
                "evidence": "reason:timed out",
                "item_id": "a",
                "retryable": True,
            },
        )

    def test_markdown(self) -> None:
        self.assertEqual(
            classify_items(self.ITEMS).to_markdown(),
            "# Dead-letter triage\n\n"
            "| Item | Category | Retryable | Evidence |\n"
            "| --- | --- | --- | --- |\n"
            "| a | timeout | yes | reason:timed out |\n"
            "| b | scope_rejection | no | error_code:scope_rejected |\n\n"
            "The Ormas team\n",
        )

    def test_markdown_escapes_item_id(self) -> None:
        report = classify_items([DeadLetterItem("a|b")])
        self.assertIn(r"| a\|b | unclassified | no | - |", report.to_markdown())

    def test_reason_text_is_not_echoed(self) -> None:
        report = classify_items(self.ITEMS)
        self.assertNotIn("hunter2", report.to_json() + report.to_markdown())

    def test_empty_batch(self) -> None:
        report = classify_items([])
        self.assertEqual(report, TriageReport(()))
        self.assertEqual(report.counts, dict.fromkeys(CATEGORIES, 0))


if __name__ == "__main__":
    unittest.main()
