import itertools
import json
import unittest

from repo_ready.swarm_utils_work_registry_reconciler import (
    DUPLICATE_RECEIPT,
    FIELD_MISMATCH,
    FINDING_KINDS,
    ORPHANED_RECEIPT,
    PRIVATE_REPO,
    PUBLIC_REPO,
    SIGNATURE,
    STALE_QUEUE_ENTRY,
    UNRECORDED_JOB,
    Finding,
    QueueEntry,
    ReconcileError,
    SettledReceipt,
    reconcile,
)


def entry(job_id, status="submitted", *, visibility=PUBLIC_REPO, graded=True):
    return QueueEntry(job_id=job_id, visibility=visibility, graded=graded, status=status)


def receipt(receipt_id, job_id, *, visibility=PUBLIC_REPO, graded=True, outcome="accepted"):
    return SettledReceipt(
        receipt_id=receipt_id,
        job_id=job_id,
        visibility=visibility,
        graded=graded,
        outcome=outcome,
    )


class TestQueueEntry(unittest.TestCase):
    def test_strips_job_id(self) -> None:
        self.assertEqual(entry("  job-1 ").job_id, "job-1")

    def test_rejects_invalid_job_id(self) -> None:
        for job_id in ("", "   ", None, 7):
            with self.subTest(job_id=job_id), self.assertRaisesRegex(ReconcileError, "job_id"):
                entry(job_id)

    def test_rejects_invalid_visibility(self) -> None:
        for visibility in ("public", "PRIVATE REPO", None):
            with self.subTest(visibility=visibility), self.assertRaisesRegex(
                ReconcileError, "visibility"
            ):
                entry("job-1", visibility=visibility)

    def test_rejects_non_bool_graded(self) -> None:
        for graded in (1, 0, "yes", None):
            with self.subTest(graded=graded), self.assertRaisesRegex(ReconcileError, "graded"):
                entry("job-1", graded=graded)

    def test_rejects_unknown_status(self) -> None:
        for status in ("done", "", None):
            with self.subTest(status=status), self.assertRaisesRegex(ReconcileError, "status"):
                entry("job-1", status=status)

    def test_from_mapping(self) -> None:
        data = {"job_id": "job-1", "visibility": PRIVATE_REPO, "graded": False, "status": "queued"}
        self.assertEqual(
            QueueEntry.from_mapping(data),
            entry("job-1", "queued", visibility=PRIVATE_REPO, graded=False),
        )

    def test_from_mapping_rejects_missing_field_and_non_mapping(self) -> None:
        with self.assertRaisesRegex(ReconcileError, "missing field 'status'"):
            QueueEntry.from_mapping({"job_id": "a", "visibility": PUBLIC_REPO, "graded": True})
        with self.assertRaisesRegex(ReconcileError, "mapping"):
            QueueEntry.from_mapping(["job-1"])


class TestSettledReceipt(unittest.TestCase):
    def test_rejects_invalid_fields(self) -> None:
        cases = [
            ("receipt_id", lambda: receipt("", "job-1")),
            ("job_id", lambda: receipt("r-1", " ")),
            ("visibility", lambda: receipt("r-1", "job-1", visibility="internal")),
            ("graded", lambda: receipt("r-1", "job-1", graded="true")),
            ("outcome", lambda: receipt("r-1", "job-1", outcome="pending")),
        ]
        for name, build in cases:
            with self.subTest(name=name), self.assertRaisesRegex(ReconcileError, name):
                build()

    def test_from_mapping(self) -> None:
        data = {
            "receipt_id": "r-1",
            "job_id": "job-1",
            "visibility": PUBLIC_REPO,
            "graded": True,
            "outcome": "rejected",
        }
        self.assertEqual(
            SettledReceipt.from_mapping(data), receipt("r-1", "job-1", outcome="rejected")
        )

    def test_from_mapping_rejects_missing_field(self) -> None:
        with self.assertRaisesRegex(ReconcileError, "missing field 'outcome'"):
            SettledReceipt.from_mapping(
                {"receipt_id": "r-1", "job_id": "j", "visibility": PUBLIC_REPO, "graded": True}
            )


class TestReconcile(unittest.TestCase):
    def test_empty_inputs_are_clean(self) -> None:
        report = reconcile([], [])
        self.assertTrue(report.is_clean)
        self.assertEqual((report.matched, report.in_flight, report.findings), ((), (), ()))

    def test_matched_and_in_flight(self) -> None:
        report = reconcile(
            [entry("job-1"), entry("job-2", "queued"), entry("job-3", "running")],
            [receipt("r-1", "job-1", outcome="rejected")],
        )
        self.assertTrue(report.is_clean)
        self.assertEqual(report.matched, ("job-1",))
        self.assertEqual(report.in_flight, ("job-2", "job-3"))

    def test_orphaned_receipt(self) -> None:
        report = reconcile([], [receipt("r-1", "job-9")])
        self.assertEqual(
            report.findings,
            (Finding(ORPHANED_RECEIPT, "job-9", "settled receipt has no local queue entry", ("r-1",)),),
        )

    def test_unrecorded_job(self) -> None:
        report = reconcile([entry("job-1")], [])
        self.assertEqual(
            report.findings,
            (Finding(UNRECORDED_JOB, "job-1", "submitted job has no settled receipt"),),
        )
        self.assertEqual(report.matched, ())

    def test_stale_queue_entry(self) -> None:
        report = reconcile([entry("job-1", "running")], [receipt("r-1", "job-1")])
        (finding,) = report.findings
        self.assertEqual(finding.kind, STALE_QUEUE_ENTRY)
        self.assertIn("running", finding.detail)
        self.assertEqual(finding.receipt_ids, ("r-1",))

    def test_duplicate_receipts_for_one_job(self) -> None:
        report = reconcile(
            [entry("job-1")], [receipt("r-2", "job-1"), receipt("r-1", "job-1")]
        )
        (finding,) = report.findings
        self.assertEqual(finding.kind, DUPLICATE_RECEIPT)
        self.assertEqual(finding.receipt_ids, ("r-1", "r-2"))

    def test_field_mismatch_reports_visibility_and_graded(self) -> None:
        report = reconcile(
            [entry("job-1", visibility=PRIVATE_REPO, graded=False)],
            [receipt("r-1", "job-1", visibility=PUBLIC_REPO, graded=True)],
        )
        (finding,) = report.findings
        self.assertEqual(finding.kind, FIELD_MISMATCH)
        self.assertEqual(
            finding.detail,
            "visibility is private repo in queue but public repo in ledger; "
            "Graded is False in queue but True in ledger",
        )

    def test_rejects_duplicate_queue_job_id(self) -> None:
        with self.assertRaisesRegex(ReconcileError, "duplicate queue job_id 'job-1'"):
            reconcile([entry("job-1"), entry("job-1", "queued")], [])

    def test_rejects_duplicate_receipt_id(self) -> None:
        with self.assertRaisesRegex(ReconcileError, "duplicate receipt_id 'r-1'"):
            reconcile([], [receipt("r-1", "job-1"), receipt("r-1", "job-2")])

    def test_rejects_wrong_item_types(self) -> None:
        with self.assertRaisesRegex(ReconcileError, "QueueEntry"):
            reconcile([{"job_id": "job-1"}], [])
        with self.assertRaisesRegex(ReconcileError, "SettledReceipt"):
            reconcile([], [entry("job-1")])

    def test_findings_sorted_by_kind_then_job(self) -> None:
        report = reconcile(
            [entry("b"), entry("a"), entry("c", "queued")],
            [receipt("r-z", "z"), receipt("r-y", "y"), receipt("r-c", "c")],
        )
        self.assertEqual(
            [(finding.kind, finding.job_id) for finding in report.findings],
            [
                (ORPHANED_RECEIPT, "y"),
                (ORPHANED_RECEIPT, "z"),
                (UNRECORDED_JOB, "a"),
                (UNRECORDED_JOB, "b"),
                (STALE_QUEUE_ENTRY, "c"),
            ],
        )
        self.assertEqual(report.findings_of(UNRECORDED_JOB)[0].job_id, "a")
        self.assertEqual(
            report.counts(),
            {
                ORPHANED_RECEIPT: 2,
                UNRECORDED_JOB: 2,
                STALE_QUEUE_ENTRY: 1,
                DUPLICATE_RECEIPT: 0,
                FIELD_MISMATCH: 0,
            },
        )

    def test_findings_of_rejects_unknown_kind(self) -> None:
        with self.assertRaises(ReconcileError):
            reconcile([], []).findings_of("missing")

    def test_result_independent_of_input_order(self) -> None:
        queue = [entry("a"), entry("b", "running"), entry("c"), entry("d", "queued")]
        ledger = [receipt("r-1", "a"), receipt("r-2", "b"), receipt("r-3", "e"), receipt("r-4", "a")]
        expected = reconcile(queue, ledger)
        for queue_order in itertools.permutations(queue):
            for ledger_order in (ledger, list(reversed(ledger))):
                with self.subTest(queue=[item.job_id for item in queue_order]):
                    self.assertEqual(reconcile(queue_order, ledger_order), expected)

    def test_accepts_generators(self) -> None:
        report = reconcile((item for item in [entry("a")]), iter([receipt("r-1", "a")]))
        self.assertEqual(report.matched, ("a",))


class TestReportOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.report = reconcile(
            [entry("job-1"), entry("job-2", "queued")], [receipt("r-9", "job-9")]
        )

    def test_to_dict_is_json_serializable(self) -> None:
        data = self.report.to_dict()
        self.assertEqual(json.loads(json.dumps(data, sort_keys=True)), data)
        self.assertFalse(data["is_clean"])
        self.assertEqual(data["in_flight"], ["job-2"])
        self.assertEqual(set(data["counts"]), set(FINDING_KINDS))
        self.assertEqual(
            data["findings"][0],
            {
                "detail": "settled receipt has no local queue entry",
                "job_id": "job-9",
                "kind": ORPHANED_RECEIPT,
                "receipt_ids": ["r-9"],
            },
        )

    def test_render_text(self) -> None:
        self.assertEqual(
            self.report.render_text(),
            "\n".join(
                [
                    "Work registry reconciliation: 2 finding(s)",
                    "Matched: 0; in flight: 1",
                    "- [orphaned_receipt] job-9: settled receipt has no local queue entry",
                    "- [unrecorded_job] job-1: submitted job has no settled receipt",
                    "",
                    "-- The Ormas team",
                ]
            ),
        )

    def test_render_text_clean_is_signed(self) -> None:
        text = reconcile([], []).render_text()
        self.assertTrue(text.startswith("Work registry reconciliation: clean"))
        self.assertTrue(text.endswith(f"-- {SIGNATURE}"))


if __name__ == "__main__":
    unittest.main()
