import hashlib
import json
import unittest

from repo_ready.bot_bridge_packet_sha_binder import (
    DIGEST_FIELD,
    BindingReport,
    PacketDigestDriftError,
    PacketShaBinderError,
    bind_submission,
    canonical_packet_bytes,
    is_valid_digest,
    packet_sha256,
    verify_submission,
    verify_submissions,
)


def packet(task_id="job_a", **extra):
    base = {
        "task_id": task_id,
        "tier": "Graded",
        "repo": {"visibility": "public repo", "path": "src/app.py"},
        "allowed_paths": ["src/app.py", "tests/test_app.py"],
        "acceptance": {"command": "pytest -q", "timeout_s": 240},
    }
    base.update(extra)
    return base


class TestCanonicalPacket(unittest.TestCase):
    def test_canonical_bytes_are_sorted_and_compact(self) -> None:
        data = canonical_packet_bytes({"b": 1, "a": [True, None, 1.5], "c": "é"})
        self.assertEqual(data, '{"a":[true,null,1.5],"b":1,"c":"é"}'.encode("utf-8"))

    def test_key_order_does_not_change_digest(self) -> None:
        forward = packet()
        reverse = dict(reversed(list(forward.items())))
        reverse["repo"] = {"path": "src/app.py", "visibility": "public repo"}
        self.assertEqual(packet_sha256(forward), packet_sha256(reverse))

    def test_digest_matches_hashlib_over_canonical_bytes(self) -> None:
        item = packet()
        expected = hashlib.sha256(
            json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            .encode("utf-8")
        ).hexdigest()
        self.assertEqual(packet_sha256(item), expected)
        self.assertTrue(is_valid_digest(expected))

    def test_digest_is_stable_across_calls(self) -> None:
        self.assertEqual(packet_sha256(packet()), packet_sha256(packet()))

    def test_empty_packet_digest(self) -> None:
        self.assertEqual(packet_sha256({}), hashlib.sha256(b"{}").hexdigest())

    def test_any_value_change_changes_digest(self) -> None:
        base = packet_sha256(packet())
        self.assertNotEqual(base, packet_sha256(packet(tier="graded")))
        self.assertNotEqual(
            base,
            packet_sha256(packet(repo={"visibility": "private repo", "path": "src/app.py"})),
        )
        self.assertNotEqual(
            base,
            packet_sha256(packet(allowed_paths=["tests/test_app.py", "src/app.py"])),
        )

    def test_tuple_and_list_encode_identically(self) -> None:
        self.assertEqual(
            packet_sha256({"paths": ("a", "b")}), packet_sha256({"paths": ["a", "b"]})
        )

    def test_rejects_non_mapping_packet(self) -> None:
        for bad in (None, [], "packet", 3):
            with self.subTest(bad=bad), self.assertRaises(PacketShaBinderError):
                canonical_packet_bytes(bad)

    def test_rejects_unsupported_values(self) -> None:
        for bad in (
            {"x": float("nan")},
            {"x": float("inf")},
            {"x": {"y": [float("-inf")]}},
            {"x": {1, 2}},
            {"x": b"bytes"},
            {"x": object()},
            {1: "non-string key"},
            {"x": {("a",): 1}},
        ):
            with self.subTest(bad=bad), self.assertRaises(PacketShaBinderError):
                packet_sha256(bad)

    def test_error_names_offending_location(self) -> None:
        with self.assertRaisesRegex(PacketShaBinderError, r"packet\.x\[1\]"):
            packet_sha256({"x": [1, float("nan")]})


class TestIsValidDigest(unittest.TestCase):
    def test_accepts_lowercase_hex(self) -> None:
        self.assertTrue(is_valid_digest("0" * 64))
        self.assertTrue(is_valid_digest("abcdef0123456789" * 4))

    def test_rejects_other_forms(self) -> None:
        for bad in (
            None,
            64,
            "",
            "0" * 63,
            "0" * 65,
            "A" * 64,
            "g" * 64,
            "sha256:" + "0" * 64,
            " " + "0" * 64,
            "0" * 64 + "\n",
        ):
            with self.subTest(bad=bad):
                self.assertFalse(is_valid_digest(bad))


class TestBindSubmission(unittest.TestCase):
    def test_stamps_digest_without_mutating_input(self) -> None:
        submission = {"task_id": "job_a", "summary": "done"}
        bound = bind_submission(submission, packet())
        self.assertEqual(bound[DIGEST_FIELD], packet_sha256(packet()))
        self.assertEqual(bound["summary"], "done")
        self.assertNotIn(DIGEST_FIELD, submission)

    def test_accepts_matching_existing_digest(self) -> None:
        digest = packet_sha256(packet())
        bound = bind_submission({DIGEST_FIELD: digest}, packet())
        self.assertEqual(bound[DIGEST_FIELD], digest)

    def test_rejects_drifted_digest(self) -> None:
        stale = packet_sha256(packet(tier="old"))
        with self.assertRaises(PacketDigestDriftError) as ctx:
            bind_submission({DIGEST_FIELD: stale}, packet())
        self.assertEqual(ctx.exception.actual, stale)
        self.assertEqual(ctx.exception.expected, packet_sha256(packet()))

    def test_rejects_malformed_existing_digest(self) -> None:
        upper = packet_sha256(packet()).upper()
        for bad in (upper, "", None, 7):
            with self.subTest(bad=bad), self.assertRaises(PacketShaBinderError):
                bind_submission({DIGEST_FIELD: bad}, packet())

    def test_rejects_task_id_mismatch(self) -> None:
        with self.assertRaisesRegex(PacketShaBinderError, "does not match"):
            bind_submission({"task_id": "job_b"}, packet())

    def test_rejects_non_mapping_submission(self) -> None:
        with self.assertRaises(PacketShaBinderError):
            bind_submission(["not", "a", "mapping"], packet())

    def test_rejects_invalid_packet(self) -> None:
        with self.assertRaises(PacketShaBinderError):
            bind_submission({}, {"x": float("nan")})

    def test_bound_submission_verifies(self) -> None:
        bound = bind_submission({"task_id": "job_a"}, packet())
        self.assertTrue(verify_submission(bound, packet()).ok)


class TestVerifySubmission(unittest.TestCase):
    def test_bound(self) -> None:
        digest = packet_sha256(packet())
        verdict = verify_submission({DIGEST_FIELD: digest}, packet())
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.status, "bound")
        self.assertEqual(verdict.task_id, "job_a")
        self.assertEqual(verdict.expected, digest)
        self.assertEqual(verdict.actual, digest)

    def test_missing(self) -> None:
        verdict = verify_submission({"task_id": "job_a"}, packet())
        self.assertEqual(verdict.status, "missing")
        self.assertFalse(verdict.ok)
        self.assertIsNone(verdict.actual)

    def test_drift(self) -> None:
        stale = packet_sha256(packet(acceptance={"command": "pytest", "timeout_s": 240}))
        verdict = verify_submission({DIGEST_FIELD: stale}, packet())
        self.assertEqual(verdict.status, "drift")
        self.assertEqual(verdict.actual, stale)
        self.assertNotEqual(verdict.expected, stale)

    def test_malformed_digest(self) -> None:
        upper = packet_sha256(packet()).upper()
        verdict = verify_submission({DIGEST_FIELD: upper}, packet())
        self.assertEqual(verdict.status, "malformed")
        self.assertEqual(verdict.actual, upper)
        verdict = verify_submission({DIGEST_FIELD: 12}, packet())
        self.assertEqual(verdict.status, "malformed")
        self.assertIsNone(verdict.actual)

    def test_malformed_submission(self) -> None:
        verdict = verify_submission("not a mapping", packet())
        self.assertEqual(verdict.status, "malformed")
        self.assertEqual(verdict.task_id, "job_a")

    def test_task_mismatch(self) -> None:
        digest = packet_sha256(packet())
        verdict = verify_submission({"task_id": "job_b", DIGEST_FIELD: digest}, packet())
        self.assertEqual(verdict.status, "task_mismatch")

    def test_invalid_packet_raises(self) -> None:
        with self.assertRaises(PacketShaBinderError):
            verify_submission({}, ["not", "a", "packet"])

    def test_to_dict_is_json_serializable(self) -> None:
        verdict = verify_submission({}, packet())
        payload = json.loads(json.dumps(verdict.to_dict(), sort_keys=True))
        self.assertEqual(payload["status"], "missing")
        self.assertFalse(payload["ok"])


class TestVerifySubmissions(unittest.TestCase):
    def pairs(self):
        good = packet("job_b")
        drifted = packet("job_a", tier="Graded", note="private repo")
        return [
            ({DIGEST_FIELD: packet_sha256(good)}, good),
            ({DIGEST_FIELD: packet_sha256(packet("job_a"))}, drifted),
        ]

    def test_orders_by_task_id_regardless_of_input_order(self) -> None:
        forward = verify_submissions(self.pairs())
        backward = verify_submissions(list(reversed(self.pairs())))
        self.assertEqual(forward, backward)
        self.assertEqual([v.task_id for v in forward.verdicts], ["job_a", "job_b"])

    def test_report_summary(self) -> None:
        report = verify_submissions(self.pairs())
        self.assertFalse(report.ok)
        self.assertEqual([v.status for v in report.failures], ["drift"])
        payload = report.to_dict()
        self.assertEqual(payload["total"], 2)
        self.assertEqual(payload["failure_count"], 1)

    def test_all_bound_report_is_ok(self) -> None:
        item = packet("job_c")
        report = verify_submissions([(bind_submission({}, item), item)])
        self.assertTrue(report.ok)
        self.assertEqual(report.failures, ())

    def test_empty_batch_is_ok(self) -> None:
        self.assertEqual(verify_submissions([]), BindingReport(()))
        self.assertTrue(verify_submissions([]).ok)

    def test_rejects_duplicate_task_ids(self) -> None:
        item = packet("job_a")
        with self.assertRaisesRegex(PacketShaBinderError, "duplicate"):
            verify_submissions([({}, item), ({}, item)])

    def test_rejects_packet_without_task_id(self) -> None:
        for bad in ({"tier": "Graded"}, {"task_id": "  "}, {"task_id": 3}, "packet"):
            with self.subTest(bad=bad), self.assertRaises(PacketShaBinderError):
                verify_submissions([({}, bad)])

    def test_rejects_malformed_pairs(self) -> None:
        for bad in (["submission", "packet"], ({},), ({}, {}, {})):
            with self.subTest(bad=bad), self.assertRaises(PacketShaBinderError):
                verify_submissions([bad])

    def test_markdown_is_deterministic_and_signed(self) -> None:
        text = verify_submissions(self.pairs()).render_markdown()
        self.assertEqual(text, verify_submissions(self.pairs()).render_markdown())
        self.assertIn("1 of 2 submission(s) bound", text)
        self.assertIn("| `job_a` | drift |", text)
        self.assertIn("| `job_b` | bound |", text)
        self.assertTrue(text.endswith("— The Ormas team\n"))


if __name__ == "__main__":
    unittest.main()
