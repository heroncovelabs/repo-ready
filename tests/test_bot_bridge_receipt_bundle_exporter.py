import json
import unittest

from repo_ready.bot_bridge_receipt_bundle_exporter import (
    SCHEMA_VERSION,
    ReceiptBundleError,
    export_receipt_bundle,
    export_receipt_bundle_json,
)
from repo_ready.modernization_certificate_builder import REDACTED, VENDOR_NAMES

RECEIPT = {
    "receipt_id": "rcpt-1",
    "repo": "acme/api",
    "visibility": "public repo",
    "title": "Upgrade runtime",
    "grade": "graded",
    "status": "accepted",
    "accepted_at": "2026-01-02T03:04:05Z",
    "changed_paths": ["src/b.py", "src/a.py", "src/a.py"],
    "checks": [{"name": "pytest", "status": "passed"}, {"name": "lint", "status": "failed"}],
}


def receipt(**kw):
    return {**RECEIPT, **kw}


class TestExport(unittest.TestCase):
    def test_basic_shape(self):
        out = export_receipt_bundle([RECEIPT])
        self.assertEqual(out["schema_version"], SCHEMA_VERSION)
        item = out["receipts"][0]
        self.assertEqual(item["grade"], "Graded")
        self.assertEqual(item["visibility"], "public repo")
        self.assertEqual(item["changed_paths"], ["src/a.py", "src/b.py"])
        self.assertEqual([c["name"] for c in item["checks"]], ["lint", "pytest"])
        self.assertEqual((item["checks_passed"], item["checks_failed"]), (1, 1))
        self.assertEqual(len(out["digest"]), 64)

    def test_only_accepted(self):
        out = export_receipt_bundle(
            [receipt(), receipt(receipt_id="x", status="rejected"), receipt(receipt_id="y", status="ACCEPTED")]
        )
        self.assertEqual([r["receipt_id"] for r in out["receipts"]], ["rcpt-1", "y"])
        self.assertEqual(out["totals"]["receipts"], 2)

    def test_empty(self):
        out = export_receipt_bundle([])
        self.assertEqual(out["receipts"], [])
        self.assertEqual(out["totals"]["receipts"], 0)

    def test_totals(self):
        out = export_receipt_bundle([receipt(), receipt(receipt_id="b", visibility="private", grade="other")])
        t = out["totals"]
        self.assertEqual((t["graded"], t["public_repo"], t["private_repo"]), (1, 1, 1))
        self.assertEqual((t["checks_passed"], t["checks_failed"]), (2, 2))

    def test_deterministic_and_order_independent(self):
        a, b = receipt(receipt_id="a"), receipt(receipt_id="b")
        self.assertEqual(export_receipt_bundle([a, b]), export_receipt_bundle([b, a]))
        self.assertEqual(export_receipt_bundle_json([a, b]), export_receipt_bundle_json([b, a]))

    def test_digest_changes(self):
        self.assertNotEqual(
            export_receipt_bundle([RECEIPT])["digest"],
            export_receipt_bundle([receipt(title="Other")])["digest"],
        )

    def test_unknown_keys_dropped(self):
        extra = receipt(hidden_balance=5, hidden_ratio=0.3, upstream="u", engine="e", secret="s3cret")
        text = export_receipt_bundle_json([extra])
        for word in ("hidden", "upstream", "engine", "s3cret"):
            self.assertNotIn(word, text)

    def test_free_text_scrubbed(self):
        vendor = VENDOR_NAMES[0]
        out = export_receipt_bundle(
            [
                receipt(
                    title=f"Fix via {vendor} tool",
                    repo="acme/reserve-x",
                    checks=[{"name": "margin check", "status": "passed"}],
                )
            ]
        )
        item = out["receipts"][0]
        self.assertEqual(item["title"], f"Fix via {REDACTED} tool")
        self.assertEqual(item["repo"], REDACTED)
        self.assertEqual(item["checks"][0]["name"], REDACTED)
        self.assertNotIn(vendor, json.dumps(out).lower())

    def test_visibility_and_grade_normalized(self):
        item = export_receipt_bundle([receipt(visibility="Private", grade="weird")])["receipts"][0]
        self.assertEqual(item["visibility"], "private repo")
        self.assertEqual(item["grade"], "")

    def test_unknown_check_status_is_failed(self):
        item = export_receipt_bundle([receipt(checks=[{"name": "n", "status": "???"}])])["receipts"][0]
        self.assertEqual(item["checks"][0]["status"], "failed")

    def test_json_roundtrip(self):
        text = export_receipt_bundle_json([RECEIPT])
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(json.loads(text), export_receipt_bundle([RECEIPT]))


class TestErrors(unittest.TestCase):
    def test_bad_container(self):
        for bad in ("abc", None, 3, {"a": 1}):
            with self.assertRaises(ReceiptBundleError):
                export_receipt_bundle(bad)

    def test_bad_receipt(self):
        with self.assertRaises(ReceiptBundleError):
            export_receipt_bundle(["x"])

    def test_missing_id(self):
        with self.assertRaises(ReceiptBundleError):
            export_receipt_bundle([receipt(receipt_id="")])

    def test_duplicate_id(self):
        with self.assertRaises(ReceiptBundleError):
            export_receipt_bundle([RECEIPT, RECEIPT])

    def test_bad_checks_and_paths(self):
        for bad in (
            receipt(checks="x"),
            receipt(checks=["x"]),
            receipt(checks=[{"status": "passed"}]),
            receipt(changed_paths=5),
        ):
            with self.assertRaises(ReceiptBundleError):
                export_receipt_bundle([bad])

    def test_rejected_receipt_not_validated(self):
        self.assertEqual(export_receipt_bundle([{"status": "rejected"}])["receipts"], [])


if __name__ == "__main__":
    unittest.main()
