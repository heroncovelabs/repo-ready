import dataclasses
import hashlib
import json
import unittest

from repo_ready.ontology_utils_audit_trail_hash_chain import (
    GENESIS_DIGEST,
    REPOSITORIES,
    STATUSES,
    AuditChain,
    AuditChainError,
    AuditEntry,
    append_entry,
    build_chain,
    canonical_payload,
    chain_digests,
    compute_digest,
    describe_chain,
    head_digest,
    is_append_only_extension,
    make_entry,
    verify_chain,
)

MUTATIONS = (
    ("public repo", "add class", "OntologyClass:Vehicle", "Graded"),
    ("private repo", "rename property", "hasWheel", "pending"),
    ("public repo", "deprecate term", "LegacyTerm", "rejected"),
)


def sample_chain() -> AuditChain:
    return build_chain(MUTATIONS)


class TestConstants(unittest.TestCase):
    def test_genesis_digest_is_64_zeros(self) -> None:
        self.assertEqual(GENESIS_DIGEST, "0" * 64)
        self.assertEqual(len(GENESIS_DIGEST), 64)

    def test_terminology(self) -> None:
        self.assertEqual(REPOSITORIES, ("public repo", "private repo"))
        self.assertIn("Graded", STATUSES)


class TestCanonicalPayload(unittest.TestCase):
    def test_is_sorted_compact_json(self) -> None:
        payload = canonical_payload(
            0, "public repo", "add class", "OntologyClass:Vehicle", "Graded",
            GENESIS_DIGEST,
        )
        self.assertEqual(
            payload,
            '{"action":"add class","previous_digest":"'
            + GENESIS_DIGEST
            + '","repository":"public repo","sequence":0,'
            '"status":"Graded","subject":"OntologyClass:Vehicle"}',
        )
        self.assertEqual(json.loads(payload)["sequence"], 0)

    def test_is_deterministic_and_ascii_only(self) -> None:
        first = canonical_payload(
            3, "private repo", "add term", "caf\u00e9", "pending", GENESIS_DIGEST
        )
        second = canonical_payload(
            3, "private repo", "add term", "caf\u00e9", "pending", GENESIS_DIGEST
        )
        self.assertEqual(first, second)
        self.assertIn("caf\\u00e9", first)
        first.encode("ascii")

    def test_field_changes_change_payload(self) -> None:
        base = canonical_payload(
            1, "public repo", "add class", "A", "Graded", GENESIS_DIGEST
        )
        variants = [
            canonical_payload(2, "public repo", "add class", "A", "Graded", GENESIS_DIGEST),
            canonical_payload(1, "private repo", "add class", "A", "Graded", GENESIS_DIGEST),
            canonical_payload(1, "public repo", "add term", "A", "Graded", GENESIS_DIGEST),
            canonical_payload(1, "public repo", "add class", "B", "Graded", GENESIS_DIGEST),
            canonical_payload(1, "public repo", "add class", "A", "pending", GENESIS_DIGEST),
            canonical_payload(1, "public repo", "add class", "A", "Graded", "1" * 64),
        ]
        for variant in variants:
            with self.subTest(variant=variant):
                self.assertNotEqual(variant, base)

    def test_rejects_invalid_inputs(self) -> None:
        good = dict(
            sequence=0,
            repository="public repo",
            action="add class",
            subject="A",
            status="Graded",
            previous_digest=GENESIS_DIGEST,
        )
        bad_overrides = [
            {"sequence": -1},
            {"sequence": True},
            {"sequence": "0"},
            {"repository": "third repo"},
            {"repository": ""},
            {"repository": None},
            {"action": "   "},
            {"action": 5},
            {"subject": ""},
            {"status": "approved"},
            {"status": 1},
            {"previous_digest": "abc"},
            {"previous_digest": "Z" * 64},
            {"previous_digest": None},
        ]
        for override in bad_overrides:
            with self.subTest(override=override), self.assertRaises(AuditChainError):
                canonical_payload(**{**good, **override})


class TestComputeDigest(unittest.TestCase):
    def test_matches_manual_sha256(self) -> None:
        payload = canonical_payload(
            0, "public repo", "add class", "A", "Graded", GENESIS_DIGEST
        )
        expected = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        self.assertEqual(
            compute_digest(0, "public repo", "add class", "A", "Graded", GENESIS_DIGEST),
            expected,
        )

    def test_digest_is_lowercase_hex_of_length_64(self) -> None:
        digest = compute_digest(
            0, "private repo", "add term", "A", "pending", GENESIS_DIGEST
        )
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, digest.lower())
        int(digest, 16)

    def test_known_vector_is_stable(self) -> None:
        # Pinned so an accidental change to the canonical form is caught.
        self.assertEqual(
            compute_digest(
                0, "public repo", "add class", "OntologyClass:Vehicle", "Graded",
                GENESIS_DIGEST,
            ),
            hashlib.sha256(
                b'{"action":"add class","previous_digest":"'
                + GENESIS_DIGEST.encode("ascii")
                + b'","repository":"public repo","sequence":0,'
                b'"status":"Graded","subject":"OntologyClass:Vehicle"}'
            ).hexdigest(),
        )


class TestMakeEntry(unittest.TestCase):
    def test_links_to_previous_digest(self) -> None:
        entry = make_entry(
            0, "public repo", "add class", "A", "Graded", GENESIS_DIGEST
        )
        self.assertEqual(entry.previous_digest, GENESIS_DIGEST)
        self.assertEqual(
            entry.digest,
            compute_digest(0, "public repo", "add class", "A", "Graded", GENESIS_DIGEST),
        )
        self.assertEqual(entry.payload()["subject"], "A")

    def test_is_frozen(self) -> None:
        entry = make_entry(0, "public repo", "add class", "A", "Graded", GENESIS_DIGEST)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.subject = "B"  # type: ignore[misc]

    def test_rejects_bad_fields(self) -> None:
        good = dict(
            sequence=0,
            repository="public repo",
            action="add class",
            subject="A",
            status="Graded",
            previous_digest=GENESIS_DIGEST,
            digest="a" * 64,
        )
        for override in (
            {"sequence": -1},
            {"sequence": 1.5},
            {"repository": "other repo"},
            {"action": ""},
            {"subject": ""},
            {"status": "done"},
            {"previous_digest": "0" * 63},
            {"digest": "A" * 64},
        ):
            with self.subTest(override=override), self.assertRaises(AuditChainError):
                AuditEntry(**{**good, **override})


class TestAppendEntry(unittest.TestCase):
    def test_append_is_pure(self) -> None:
        empty = AuditChain()
        first = append_entry(empty, "public repo", "add class", "A", "Graded")
        self.assertEqual(len(empty), 0)
        self.assertEqual(len(first), 1)
        self.assertEqual(first.entries[0].sequence, 0)
        self.assertEqual(first.entries[0].previous_digest, GENESIS_DIGEST)

    def test_sequences_and_links_advance(self) -> None:
        chain = sample_chain()
        self.assertEqual([entry.sequence for entry in chain], [0, 1, 2])
        self.assertEqual(chain.entries[0].previous_digest, GENESIS_DIGEST)
        for previous, current in zip(chain.entries, chain.entries[1:]):
            self.assertEqual(current.previous_digest, previous.digest)

    def test_default_status_is_pending(self) -> None:
        chain = append_entry(AuditChain(), "private repo", "add term", "A")
        self.assertEqual(chain.entries[0].status, "pending")

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(AuditChainError):
            append_entry("not a chain", "public repo", "add class", "A")  # type: ignore[arg-type]
        with self.assertRaises(AuditChainError):
            append_entry(AuditChain(), "third repo", "add class", "A")
        with self.assertRaises(AuditChainError):
            append_entry(AuditChain(), "public repo", "add class", "A", "approved")


class TestBuildChain(unittest.TestCase):
    def test_builds_expected_chain(self) -> None:
        chain = sample_chain()
        self.assertEqual(len(chain), 3)
        self.assertEqual(
            [(entry.repository, entry.action, entry.status) for entry in chain],
            [
                ("public repo", "add class", "Graded"),
                ("private repo", "rename property", "pending"),
                ("public repo", "deprecate term", "rejected"),
            ],
        )
        self.assertTrue(verify_chain(chain).ok)

    def test_empty_input(self) -> None:
        chain = build_chain([])
        self.assertEqual(len(chain), 0)
        self.assertEqual(chain.head_digest, GENESIS_DIGEST)
        self.assertEqual(chain.digests(), ())
        self.assertTrue(verify_chain(chain).ok)

    def test_accepts_generator_and_lists(self) -> None:
        from_generator = build_chain(iter(MUTATIONS))
        from_lists = build_chain([list(item) for item in MUTATIONS])
        self.assertEqual(from_generator, from_lists)

    def test_deterministic_across_runs(self) -> None:
        self.assertEqual(sample_chain().digests(), sample_chain().digests())

    def test_rejects_malformed_mutations(self) -> None:
        for bad in (
            [("public repo", "add class")],
            [("public repo", "add class", "A", "Graded", "extra")],
            ["public repo"],
            [None],
            [(None, "add class", "A")],
            [("public repo", "add class", "A", "approved")],
        ):
            with self.subTest(bad=bad), self.assertRaises(AuditChainError):
                build_chain(bad)  # type: ignore[arg-type]


class TestVerifyChain(unittest.TestCase):
    def test_valid_chain(self) -> None:
        result = verify_chain(sample_chain())
        self.assertTrue(result.ok)
        self.assertEqual(result.length, 3)
        self.assertIsNone(result.broken_index)
        self.assertEqual(result.reason, "")
        self.assertEqual(result.head_digest, sample_chain().head_digest)
        self.assertIn("chain ok", result.describe())

    def test_tampered_field_is_detected(self) -> None:
        chain = sample_chain()
        tampered = dataclasses.replace(chain.entries[1], subject="OtherTerm")
        broken = AuditChain((chain.entries[0], tampered, chain.entries[2]))
        result = verify_chain(broken)
        self.assertFalse(result.ok)
        self.assertEqual(result.broken_index, 1)
        self.assertIn("digest does not match", result.reason)
        self.assertIn("chain broken at index 1", result.describe())

    def test_tampered_digest_is_detected(self) -> None:
        chain = sample_chain()
        tampered = dataclasses.replace(chain.entries[0], digest="f" * 64)
        result = verify_chain(AuditChain((tampered, *chain.entries[1:])))
        self.assertFalse(result.ok)
        self.assertEqual(result.broken_index, 0)

    def test_broken_link_is_detected(self) -> None:
        chain = sample_chain()
        relinked = make_entry(
            1, "private repo", "rename property", "hasWheel", "pending", "1" * 64
        )
        result = verify_chain(AuditChain((chain.entries[0], relinked)))
        self.assertFalse(result.ok)
        self.assertEqual(result.broken_index, 1)
        self.assertIn("previous_digest", result.reason)

    def test_reordered_entries_are_detected(self) -> None:
        chain = sample_chain()
        reordered = AuditChain(
            (chain.entries[1], chain.entries[0], chain.entries[2])
        )
        self.assertFalse(verify_chain(reordered).ok)

    def test_dropped_entry_is_detected(self) -> None:
        chain = sample_chain()
        result = verify_chain(AuditChain((chain.entries[0], chain.entries[2])))
        self.assertFalse(result.ok)
        self.assertEqual(result.broken_index, 1)
        self.assertIn("expected sequence 1", result.reason)

    def test_duplicated_entry_is_detected(self) -> None:
        chain = sample_chain()
        result = verify_chain(AuditChain((chain.entries[0], chain.entries[0])))
        self.assertFalse(result.ok)
        self.assertEqual(result.broken_index, 1)

    def test_rejects_non_chain(self) -> None:
        with self.assertRaises(AuditChainError):
            verify_chain([sample_chain()])  # type: ignore[arg-type]


class TestAuditChainContainer(unittest.TestCase):
    def test_rejects_bad_entries(self) -> None:
        for bad in ("abc", 5, [("public repo",)], [None]):
            with self.subTest(bad=bad), self.assertRaises(AuditChainError):
                AuditChain(bad)  # type: ignore[arg-type]

    def test_is_frozen_and_iterable(self) -> None:
        chain = sample_chain()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            chain.entries = ()  # type: ignore[misc]
        self.assertEqual(list(chain), list(chain.entries))

    def test_helpers(self) -> None:
        chain = sample_chain()
        self.assertEqual(chain_digests(chain), chain.digests())
        self.assertEqual(head_digest(chain), chain.entries[-1].digest)
        self.assertEqual(head_digest(AuditChain()), GENESIS_DIGEST)
        for helper in (chain_digests, head_digest, describe_chain):
            with self.subTest(helper=helper.__name__), self.assertRaises(AuditChainError):
                helper("nope")  # type: ignore[arg-type]


class TestAppendOnlyExtension(unittest.TestCase):
    def test_extension_is_recognized(self) -> None:
        prefix = build_chain(MUTATIONS[:2])
        full = sample_chain()
        self.assertTrue(is_append_only_extension(prefix, full))
        self.assertTrue(is_append_only_extension(full, full))
        self.assertTrue(is_append_only_extension(AuditChain(), full))

    def test_shorter_or_divergent_candidate_is_rejected(self) -> None:
        prefix = build_chain(MUTATIONS[:2])
        full = sample_chain()
        self.assertFalse(is_append_only_extension(full, prefix))
        divergent = append_entry(
            build_chain(MUTATIONS[:1]), "private repo", "add term", "Other", "pending"
        )
        self.assertFalse(is_append_only_extension(prefix, divergent))

    def test_invalid_chain_is_rejected(self) -> None:
        chain = sample_chain()
        tampered = AuditChain(
            (dataclasses.replace(chain.entries[0], subject="X"), *chain.entries[1:])
        )
        self.assertFalse(is_append_only_extension(tampered, chain))
        with self.assertRaises(AuditChainError):
            is_append_only_extension(chain, "nope")  # type: ignore[arg-type]


class TestDescribeChain(unittest.TestCase):
    def test_summary_is_deterministic_and_signed(self) -> None:
        chain = sample_chain()
        text = describe_chain(chain)
        self.assertEqual(text, describe_chain(sample_chain()))
        self.assertIn("ontology audit trail: 3 entries", text)
        self.assertIn(chain.head_digest, text)
        self.assertIn("verification: chain ok", text)
        self.assertIn("#0 public repo add class OntologyClass:Vehicle [Graded]", text)
        self.assertTrue(text.endswith("-- The Ormas team"))

    def test_empty_chain_summary(self) -> None:
        text = describe_chain(AuditChain())
        self.assertIn("ontology audit trail: 0 entries", text)
        self.assertIn(GENESIS_DIGEST, text)

    def test_broken_chain_summary_reports_failure(self) -> None:
        chain = sample_chain()
        broken = AuditChain(
            (dataclasses.replace(chain.entries[0], status="pending"), *chain.entries[1:])
        )
        self.assertIn("chain broken at index 0", describe_chain(broken))


if __name__ == "__main__":
    unittest.main()
