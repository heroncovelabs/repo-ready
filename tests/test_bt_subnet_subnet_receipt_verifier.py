import hashlib
import json
import unittest

from repo_ready.bt_subnet_subnet_receipt_verifier import (
    CONTRACT_DIGEST_MISMATCH,
    DUPLICATE_TASK,
    INVALID_DIGEST,
    INVALID_FIELD,
    MALFORMED_RECEIPT,
    MISSING_FIELD,
    RECEIPT_DIGEST_MISMATCH,
    UNENCODABLE_RECEIPT,
    UNKNOWN_TASK,
    ReceiptIssue,
    ReceiptVerifierError,
    VerificationReport,
    canonical_json,
    compute_digest,
    contract_digest,
    is_valid_digest,
    receipt_digest,
    seal_receipt,
    verify_receipts,
)

CONTRACTS = {
    "job_public": {
        "result": "Add a smoke test to the public repo.",
        "criteria": [{"id": "C1", "must": True}],
        "policy_version": "graded-v0",
    },
    "job_private": {
        "result": "Pin CI actions in the private repo.",
        "criteria": [{"id": "C1", "must": True}, {"id": "C2", "must": False}],
        "policy_version": "graded-v0",
    },
}


def make_receipt(task_id: str, **extra: object) -> dict:
    body = {
        "task_id": task_id,
        "contract_digest": contract_digest(CONTRACTS[task_id]),
        "artifact_digest": compute_digest({"files": ["src/a.py"]}),
        "status": "accepted",
        "signed_by": "The Ormas team",
    }
    body.update(extra)
    return seal_receipt(body)


class DigestTests(unittest.TestCase):
    def test_canonical_json_is_key_order_independent(self) -> None:
        self.assertEqual(canonical_json({"b": 1, "a": [2, 3]}), b'{"a":[2,3],"b":1}')
        self.assertEqual(canonical_json({"a": 1, "b": 2}), canonical_json({"b": 2, "a": 1}))

    def test_canonical_json_keeps_unicode_as_utf8(self) -> None:
        self.assertEqual(canonical_json({"k": "é"}), '{"k":"é"}'.encode("utf-8"))

    def test_canonical_json_rejects_unrepresentable_values(self) -> None:
        for value in (float("nan"), float("inf"), {1: "a"}, [{None: 1}], {"s": {1, 2}}):
            with self.subTest(value=value), self.assertRaises(ReceiptVerifierError):
                canonical_json(value)

    def test_compute_digest_matches_sha256_of_canonical_json(self) -> None:
        value = {"task_id": "job_public", "n": 1}
        expected = hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.assertEqual(compute_digest(value), "sha256:" + expected)

    def test_is_valid_digest(self) -> None:
        self.assertTrue(is_valid_digest("sha256:" + "0" * 64))
        for value in (
            None,
            42,
            "",
            "0" * 64,
            "sha256:" + "0" * 63,
            "sha256:" + "A" * 64,
            "sha512:" + "0" * 64,
            "sha256:" + "0" * 64 + "\n",
        ):
            with self.subTest(value=value):
                self.assertFalse(is_valid_digest(value))

    def test_receipt_digest_ignores_own_field_only(self) -> None:
        receipt = make_receipt("job_public")
        self.assertEqual(receipt_digest(receipt), receipt["receipt_digest"])
        changed = dict(receipt, receipt_digest="sha256:" + "f" * 64)
        self.assertEqual(receipt_digest(changed), receipt["receipt_digest"])
        tampered = dict(receipt, status="rejected")
        self.assertNotEqual(receipt_digest(tampered), receipt["receipt_digest"])

    def test_seal_receipt_does_not_mutate_input(self) -> None:
        body = {"task_id": "job_public"}
        sealed = seal_receipt(body)
        self.assertNotIn("receipt_digest", body)
        self.assertTrue(is_valid_digest(sealed["receipt_digest"]))

    def test_non_mapping_inputs_raise(self) -> None:
        with self.assertRaises(ReceiptVerifierError):
            contract_digest(["not", "a", "mapping"])  # type: ignore[arg-type]
        with self.assertRaises(ReceiptVerifierError):
            receipt_digest("receipt")  # type: ignore[arg-type]


class VerifyReceiptsTests(unittest.TestCase):
    def codes(self, report: VerificationReport) -> list[tuple[int, str]]:
        return [(issue.index, issue.code) for issue in report.issues]

    def test_valid_receipts_verify(self) -> None:
        receipts = [make_receipt("job_public"), make_receipt("job_private")]
        report = verify_receipts(receipts, CONTRACTS)
        self.assertTrue(report.ok)
        self.assertEqual(report.checked, 2)
        self.assertEqual(report.verified, ("job_public", "job_private"))

    def test_empty_batch_is_ok(self) -> None:
        report = verify_receipts([], CONTRACTS)
        self.assertEqual(report, VerificationReport(checked=0, verified=(), issues=()))
        self.assertTrue(report.ok)

    def test_tampered_receipt_body_is_detected(self) -> None:
        receipt = dict(make_receipt("job_public"), status="rejected")
        report = verify_receipts([receipt], CONTRACTS)
        self.assertEqual(
            report.issues,
            (
                ReceiptIssue(
                    0,
                    "job_public",
                    RECEIPT_DIGEST_MISMATCH,
                    "'receipt_digest' does not match receipt body",
                ),
            ),
        )
        self.assertEqual(report.verified, ())

    def test_contract_binding_to_other_task_is_detected(self) -> None:
        receipt = make_receipt(
            "job_public", contract_digest=contract_digest(CONTRACTS["job_private"])
        )
        report = verify_receipts([receipt], CONTRACTS)
        self.assertEqual(self.codes(report), [(0, CONTRACT_DIGEST_MISMATCH)])

    def test_changed_contract_breaks_binding(self) -> None:
        receipt = make_receipt("job_public")
        amended = dict(CONTRACTS)
        amended["job_public"] = dict(CONTRACTS["job_public"], policy_version="graded-v1")
        report = verify_receipts([receipt], amended)
        self.assertEqual(self.codes(report), [(0, CONTRACT_DIGEST_MISMATCH)])

    def test_contract_key_order_does_not_matter(self) -> None:
        receipt = make_receipt("job_public")
        reordered = {"job_public": dict(reversed(list(CONTRACTS["job_public"].items())))}
        self.assertTrue(verify_receipts([receipt], reordered).ok)

    def test_unknown_task_is_reported(self) -> None:
        receipt = seal_receipt(
            {"task_id": "job_missing", "contract_digest": "sha256:" + "0" * 64}
        )
        report = verify_receipts([receipt], CONTRACTS)
        self.assertEqual(self.codes(report), [(0, UNKNOWN_TASK)])
        self.assertEqual(report.issues[0].task_id, "job_missing")

    def test_duplicate_task_is_reported_after_first(self) -> None:
        first = make_receipt("job_public")
        second = make_receipt("job_public", status="redelivered")
        report = verify_receipts([first, second], CONTRACTS)
        self.assertEqual(self.codes(report), [(1, DUPLICATE_TASK)])
        self.assertEqual(report.verified, ("job_public",))

    def test_missing_fields_are_reported_in_field_order(self) -> None:
        report = verify_receipts([{}], CONTRACTS)
        self.assertEqual(
            [issue.detail for issue in report.issues],
            [
                "missing required field 'task_id'",
                "missing required field 'contract_digest'",
                "missing required field 'receipt_digest'",
            ],
        )
        self.assertTrue(all(issue.code == MISSING_FIELD for issue in report.issues))
        self.assertTrue(all(issue.task_id is None for issue in report.issues))

    def test_invalid_task_id_and_digests(self) -> None:
        receipt = {"task_id": "", "contract_digest": "abc", "receipt_digest": 7}
        report = verify_receipts([receipt], CONTRACTS)
        self.assertEqual(
            self.codes(report),
            [(0, INVALID_FIELD), (0, INVALID_DIGEST), (0, INVALID_DIGEST)],
        )

    def test_non_mapping_receipt_is_malformed(self) -> None:
        report = verify_receipts(["receipt", None, make_receipt("job_private")], CONTRACTS)
        self.assertEqual(self.codes(report), [(0, MALFORMED_RECEIPT), (1, MALFORMED_RECEIPT)])
        self.assertEqual(report.verified, ("job_private",))

    def test_unencodable_receipt_is_reported(self) -> None:
        receipt = make_receipt("job_public")
        receipt["score"] = float("nan")
        report = verify_receipts([receipt], CONTRACTS)
        self.assertEqual(self.codes(report), [(0, UNENCODABLE_RECEIPT)])

    def test_invalid_top_level_inputs_raise(self) -> None:
        for receipts, contracts in (
            ("receipts", CONTRACTS),
            (b"receipts", CONTRACTS),
            ({"a": 1}, CONTRACTS),
            ([], ["job_public"]),
            ([], {"": {}}),
            ([], {1: {}}),
            ([], {"job_public": "not a mapping"}),
            ([], {"job_public": {"x": float("nan")}}),
        ):
            with self.subTest(receipts=receipts, contracts=contracts):
                with self.assertRaises(ReceiptVerifierError):
                    verify_receipts(receipts, contracts)  # type: ignore[arg-type]

    def test_report_is_deterministic_and_serialisable(self) -> None:
        receipts = [
            make_receipt("job_private"),
            dict(make_receipt("job_public"), status="rejected"),
            {},
        ]
        first = verify_receipts(receipts, CONTRACTS)
        second = verify_receipts(receipts, CONTRACTS)
        self.assertEqual(first, second)
        summary = first.to_dict()
        self.assertEqual(json.loads(json.dumps(summary)), summary)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["checked"], 3)
        self.assertEqual(summary["verified"], ["job_private"])
        self.assertEqual(len(summary["issues"]), 4)

    def test_issue_details_do_not_echo_receipt_values(self) -> None:
        receipt = dict(make_receipt("job_public"), note="hunter2")
        receipt["receipt_digest"] = "sha256:" + "0" * 64
        report = verify_receipts([receipt], CONTRACTS)
        self.assertNotIn("hunter2", json.dumps(report.to_dict()))


if __name__ == "__main__":
    unittest.main()
