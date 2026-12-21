import hashlib
import json
import unittest

from repo_ready.bt_subnet_enclave_pcr_allowlist import (
    FINDING_DIGEST_MISMATCH,
    FINDING_PCR_MISMATCH,
    FINDING_PCR_MISSING,
    PcrAllowlistError,
    PcrFinding,
    ReleaseManifest,
    manifest_digest,
    normalize_measurements,
    parse_manifest,
    verify_attestation,
)

PCR0 = "a0" * 48
PCR1 = "b1" * 48
PCR2 = "c2" * 48
OTHER = "ff" * 48


def make_manifest(**overrides):
    fields = {
        "release": "public-repo-enclave-1.2.0",
        "hash_alg": "sha384",
        "pcrs": {0: PCR0, 1: PCR1, 2: PCR2},
    }
    fields.update(overrides)
    return ReleaseManifest(**fields)


class TestReleaseManifest(unittest.TestCase):
    def test_normalizes_keys_and_values(self) -> None:
        manifest = make_manifest(pcrs={"2": PCR2.upper(), 0: "0x" + PCR0})
        self.assertEqual(dict(manifest.pcrs), {0: PCR0, 2: PCR2})
        self.assertEqual(list(manifest.pcrs), [0, 2])

    def test_pcrs_are_read_only(self) -> None:
        manifest = make_manifest()
        with self.assertRaises(TypeError):
            manifest.pcrs[3] = PCR0  # type: ignore[index]

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            {"release": ""},
            {"release": "   "},
            {"release": " padded "},
            {"release": 7},
            {"hash_alg": "md5"},
            {"pcrs": {}},
            {"pcrs": [PCR0]},
            {"pcrs": {24: PCR0}},
            {"pcrs": {-1: PCR0}},
            {"pcrs": {True: PCR0}},
            {"pcrs": {"x": PCR0}},
            {"pcrs": {1.0: PCR0}},
            {"pcrs": {0: PCR0, "0": PCR0}},
            {"pcrs": {0: PCR0[:-2]}},
            {"pcrs": {0: "zz" * 48}},
            {"pcrs": {0: 123}},
            {"pcrs": {0: "a0" * 32}},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(PcrAllowlistError):
                    make_manifest(**overrides)

    def test_hash_alg_controls_length(self) -> None:
        manifest = make_manifest(hash_alg="sha256", pcrs={0: "ab" * 32})
        self.assertEqual(manifest.pcrs[0], "ab" * 32)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PcrAllowlistError, ValueError))


class TestManifestDigest(unittest.TestCase):
    def test_digest_matches_canonical_json(self) -> None:
        manifest = make_manifest()
        canonical = json.dumps(
            {
                "hash_alg": "sha384",
                "pcrs": {"0": PCR0, "1": PCR1, "2": PCR2},
                "release": "public-repo-enclave-1.2.0",
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        self.assertEqual(manifest.to_canonical_json(), canonical)
        self.assertEqual(
            manifest_digest(manifest),
            hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        )

    def test_digest_independent_of_input_order_and_case(self) -> None:
        first = make_manifest(pcrs={0: PCR0, 1: PCR1, 2: PCR2})
        second = make_manifest(pcrs={2: PCR2.upper(), "1": PCR1, 0: "0X" + PCR0})
        self.assertEqual(manifest_digest(first), manifest_digest(second))

    def test_digest_changes_with_content(self) -> None:
        base = manifest_digest(make_manifest())
        self.assertNotEqual(base, manifest_digest(make_manifest(release="other")))
        self.assertNotEqual(
            base, manifest_digest(make_manifest(pcrs={0: PCR0, 1: PCR1, 2: OTHER}))
        )

    def test_rejects_non_manifest(self) -> None:
        with self.assertRaises(PcrAllowlistError):
            manifest_digest({"release": "x"})  # type: ignore[arg-type]


class TestParseManifest(unittest.TestCase):
    def test_round_trip(self) -> None:
        manifest = make_manifest()
        parsed = parse_manifest(manifest.to_canonical_json())
        self.assertEqual(parsed.release, manifest.release)
        self.assertEqual(dict(parsed.pcrs), dict(manifest.pcrs))
        self.assertEqual(manifest_digest(parsed), manifest_digest(manifest))

    def test_rejects_malformed_documents(self) -> None:
        good = {"release": "r1", "hash_alg": "sha384", "pcrs": {"0": PCR0}}
        cases = [
            "not json",
            "[]",
            json.dumps({k: v for k, v in good.items() if k != "pcrs"}),
            json.dumps({**good, "extra": 1}),
            json.dumps({**good, "pcrs": [PCR0]}),
            json.dumps({**good, "pcrs": {"0": PCR0[:10]}}),
        ]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(PcrAllowlistError):
                    parse_manifest(text)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(PcrAllowlistError):
            parse_manifest(b"{}")  # type: ignore[arg-type]


class TestVerifyAttestation(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = make_manifest()
        self.pinned = manifest_digest(self.manifest)

    def test_all_pinned_pcrs_match(self) -> None:
        attested = {0: PCR0, 1: PCR1, 2: PCR2, 8: OTHER}
        result = verify_attestation(attested, self.manifest, self.pinned)
        self.assertTrue(result.ok)
        self.assertEqual(result.findings, ())
        self.assertEqual(result.manifest_digest, self.pinned)
        self.assertEqual(
            result.summary(),
            "PASS release public-repo-enclave-1.2.0: all pinned PCRs match",
        )

    def test_accepts_formatting_variants(self) -> None:
        attested = {"0": "0x" + PCR0.upper(), 1: PCR1, 2: PCR2}
        result = verify_attestation(attested, self.manifest, self.pinned.upper())
        self.assertTrue(result.ok)

    def test_reports_mismatch_and_missing_sorted(self) -> None:
        attested = {2: OTHER, 1: PCR1}
        result = verify_attestation(attested, self.manifest, self.pinned)
        self.assertFalse(result.ok)
        self.assertEqual(
            result.findings,
            (
                PcrFinding(FINDING_PCR_MISSING, 0, "PCR0 was not attested"),
                PcrFinding(
                    FINDING_PCR_MISMATCH,
                    2,
                    f"PCR2 attested {OTHER}, expected {PCR2}",
                ),
            ),
        )
        self.assertEqual(
            result.summary().splitlines()[0],
            "FAIL release public-repo-enclave-1.2.0: 2 finding(s)",
        )

    def test_digest_mismatch_short_circuits(self) -> None:
        tampered = make_manifest(pcrs={0: PCR0, 1: PCR1, 2: OTHER})
        attested = {0: PCR0, 1: PCR1, 2: OTHER}
        result = verify_attestation(attested, tampered, self.pinned)
        self.assertFalse(result.ok)
        self.assertEqual(len(result.findings), 1)
        finding = result.findings[0]
        self.assertEqual(finding.kind, FINDING_DIGEST_MISMATCH)
        self.assertIsNone(finding.pcr)
        self.assertIn(self.pinned, finding.detail)

    def test_empty_attestation_reports_all_missing(self) -> None:
        result = verify_attestation({}, self.manifest, self.pinned)
        self.assertEqual(
            [(f.kind, f.pcr) for f in result.findings],
            [(FINDING_PCR_MISSING, 0), (FINDING_PCR_MISSING, 1), (FINDING_PCR_MISSING, 2)],
        )

    def test_is_deterministic(self) -> None:
        forward = {0: OTHER, 1: OTHER, 2: OTHER}
        backward = dict(reversed(list(forward.items())))
        first = verify_attestation(forward, self.manifest, self.pinned)
        second = verify_attestation(backward, self.manifest, self.pinned)
        self.assertEqual(first, second)

    def test_rejects_invalid_pinned_digest(self) -> None:
        for pinned in ["", "abc", "g" * 64, self.pinned + "00", None]:
            with self.subTest(pinned=pinned):
                with self.assertRaises(PcrAllowlistError):
                    verify_attestation({0: PCR0}, self.manifest, pinned)  # type: ignore[arg-type]

    def test_rejects_invalid_attested_values(self) -> None:
        cases = [
            {0: "a0" * 32},
            {0: None},
            {99: PCR0},
            [PCR0],
        ]
        for attested in cases:
            with self.subTest(attested=attested):
                with self.assertRaises(PcrAllowlistError):
                    verify_attestation(attested, self.manifest, self.pinned)  # type: ignore[arg-type]


class TestNormalizeMeasurements(unittest.TestCase):
    def test_rejects_unknown_hash_alg(self) -> None:
        with self.assertRaises(PcrAllowlistError):
            normalize_measurements({0: PCR0}, "sha1")

    def test_empty_mapping_is_allowed(self) -> None:
        self.assertEqual(dict(normalize_measurements({}, "sha384")), {})


if __name__ == "__main__":
    unittest.main()
