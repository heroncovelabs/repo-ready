import json
import unittest

from repo_ready.baseline_ratchet import (
    build_baseline,
    diff_against_baseline,
    fingerprint_finding,
)
from repo_ready.hermetic import HermeticFinding
from repo_ready.models import FAIL, WARN, Finding


def herm(relpath: str = "Dockerfile", line: int = 1, rule: str = "HERM001") -> HermeticFinding:
    return HermeticFinding(rule, "warn", relpath, line, "FROM image is not pinned")


class TestFingerprint(unittest.TestCase):
    def test_is_sha256_hex(self) -> None:
        fingerprint = fingerprint_finding(herm())
        self.assertRegex(fingerprint, r"^[0-9a-f]{64}$")

    def test_is_deterministic(self) -> None:
        self.assertEqual(fingerprint_finding(herm()), fingerprint_finding(herm()))

    def test_ignores_line_and_severity(self) -> None:
        moved = HermeticFinding("HERM001", "error", "Dockerfile", 42, "FROM image is not pinned")
        self.assertEqual(fingerprint_finding(herm()), fingerprint_finding(moved))

    def test_distinguishes_rule_path_and_message(self) -> None:
        base = fingerprint_finding(herm())
        self.assertNotEqual(base, fingerprint_finding(herm(rule="HERM002")))
        self.assertNotEqual(base, fingerprint_finding(herm(relpath="other/Dockerfile")))
        other_message = HermeticFinding("HERM001", "warn", "Dockerfile", 1, "different")
        self.assertNotEqual(base, fingerprint_finding(other_message))

    def test_report_finding_evidence_is_order_and_line_insensitive(self) -> None:
        a = Finding("lock-missing", WARN, "no lockfile", ("b.txt", "a.txt"))
        b = {"id": "lock-missing", "message": "no lockfile", "evidence": ["a.txt:3:1", "./b.txt"]}
        self.assertEqual(fingerprint_finding(a), fingerprint_finding(b))

    def test_mapping_and_object_agree(self) -> None:
        as_dict = {
            "rule_id": "HERM001",
            "severity": "warn",
            "relpath": "Dockerfile",
            "line": 1,
            "message": "FROM image is not pinned",
        }
        self.assertEqual(fingerprint_finding(as_dict), fingerprint_finding(herm()))

    def test_windows_separators_are_normalized(self) -> None:
        self.assertEqual(
            fingerprint_finding({"id": "X", "path": "src\\a.py"}),
            fingerprint_finding({"id": "X", "path": "src/a.py"}),
        )

    def test_repo_level_finding_without_paths(self) -> None:
        finding = Finding("no-tests", FAIL, "no test command found")
        self.assertRegex(fingerprint_finding(finding), r"^[0-9a-f]{64}$")

    def test_missing_rule_identifier_is_rejected(self) -> None:
        for finding in ({}, {"message": "m"}, {"id": "   "}, object(), None):
            with self.subTest(finding=finding):
                with self.assertRaises(ValueError):
                    fingerprint_finding(finding)

    def test_wrong_field_types_are_rejected_without_echoing_values(self) -> None:
        secret = b"hunter2-secret-token"
        cases = (
            {"id": 7},
            {"id": "X", "message": secret},
            {"id": "X", "evidence": [secret]},
            {"id": "X", "evidence": 5},
            {"id": "X", "evidence": {"a": 1}},
        )
        for finding in cases:
            with self.subTest(finding=finding):
                with self.assertRaises(TypeError) as ctx:
                    fingerprint_finding(finding)
                self.assertNotIn("hunter2", str(ctx.exception))


class TestBuildBaseline(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(build_baseline([]), {"version": 1, "fingerprints": {}})

    def test_counts_duplicates_and_sorts_keys(self) -> None:
        findings = [herm(line=1), herm(line=9), herm(relpath="b/Dockerfile")]
        baseline = build_baseline(findings)
        self.assertEqual(baseline["version"], 1)
        self.assertEqual(sorted(baseline["fingerprints"].values()), [1, 2])
        self.assertEqual(list(baseline["fingerprints"]), sorted(baseline["fingerprints"]))

    def test_order_independent_and_json_stable(self) -> None:
        findings = [herm(), herm(rule="HERM002"), herm(relpath="x")]
        first = json.dumps(build_baseline(findings))
        second = json.dumps(build_baseline(list(reversed(findings))))
        self.assertEqual(first, second)

    def test_accepts_generators(self) -> None:
        self.assertEqual(build_baseline(herm() for _ in range(2)), build_baseline([herm(), herm()]))

    def test_does_not_store_messages_or_paths(self) -> None:
        finding = {"id": "SECRET", "path": "config/.env", "message": "token=hunter2"}
        dumped = json.dumps(build_baseline([finding]))
        for fragment in ("hunter2", ".env", "SECRET"):
            self.assertNotIn(fragment, dumped)

    def test_rejects_non_iterables(self) -> None:
        for findings in (None, 5, "HERM001", b"x", {"id": "X"}):
            with self.subTest(findings=findings):
                with self.assertRaises(TypeError):
                    build_baseline(findings)  # type: ignore[arg-type]


class TestDiffAgainstBaseline(unittest.TestCase):
    def test_no_changes(self) -> None:
        findings = [herm(), herm(rule="HERM002")]
        result = diff_against_baseline(findings, build_baseline(findings))
        self.assertEqual(
            result, {"new_findings": [], "resolved_findings": [], "unchanged_count": 2}
        )

    def test_empty_current_and_empty_baseline(self) -> None:
        self.assertEqual(
            diff_against_baseline([], build_baseline([])),
            {"new_findings": [], "resolved_findings": [], "unchanged_count": 0},
        )

    def test_new_resolved_and_unchanged(self) -> None:
        legacy = herm()
        fixed = herm(rule="HERM002")
        regression = herm(relpath="new/Dockerfile")
        baseline = build_baseline([legacy, fixed])
        result = diff_against_baseline([regression, legacy], baseline)
        self.assertEqual(result["new_findings"], [regression])
        self.assertEqual(result["resolved_findings"], [fingerprint_finding(fixed)])
        self.assertEqual(result["unchanged_count"], 1)

    def test_shifted_lines_are_not_regressions(self) -> None:
        baseline = build_baseline([herm(line=3)])
        result = diff_against_baseline([herm(line=30)], baseline)
        self.assertEqual(result["new_findings"], [])
        self.assertEqual(result["unchanged_count"], 1)

    def test_extra_duplicate_occurrence_is_new(self) -> None:
        baseline = build_baseline([herm(line=1)])
        later = herm(line=5)
        result = diff_against_baseline([herm(line=1), later], baseline)
        self.assertEqual(result["new_findings"], [later])
        self.assertEqual(result["unchanged_count"], 1)

    def test_fewer_duplicates_are_resolved_per_occurrence(self) -> None:
        baseline = build_baseline([herm(line=1), herm(line=2), herm(line=3)])
        result = diff_against_baseline([herm(line=1)], baseline)
        self.assertEqual(result["resolved_findings"], [fingerprint_finding(herm())] * 2)
        self.assertEqual(result["unchanged_count"], 1)

    def test_everything_new_against_empty_baseline(self) -> None:
        findings = [herm(), herm(rule="HERM004")]
        result = diff_against_baseline(findings, build_baseline([]))
        self.assertEqual(len(result["new_findings"]), 2)
        self.assertEqual(result["unchanged_count"], 0)

    def test_output_is_deterministic_across_input_order(self) -> None:
        old = [herm(rule="HERM003")]
        current = [herm(rule=f"HERM00{n}") for n in range(1, 5)] + [herm(relpath="z")]
        baseline = build_baseline(old + [herm(relpath="gone")])
        forward = diff_against_baseline(current, baseline)
        backward = diff_against_baseline(list(reversed(current)), baseline)
        self.assertEqual(forward, backward)
        fingerprints = [fingerprint_finding(f) for f in forward["new_findings"]]
        self.assertEqual(fingerprints, sorted(fingerprints))

    def test_baseline_survives_json_round_trip(self) -> None:
        findings = [herm(), herm(rule="HERM002")]
        baseline = json.loads(json.dumps(build_baseline(findings)))
        result = diff_against_baseline(findings, baseline)
        self.assertEqual(result["unchanged_count"], 2)

    def test_does_not_mutate_baseline(self) -> None:
        baseline = build_baseline([herm(), herm()])
        snapshot = json.dumps(baseline)
        diff_against_baseline([], baseline)
        self.assertEqual(json.dumps(baseline), snapshot)

    def test_malformed_baselines_are_rejected(self) -> None:
        valid = "a" * 64
        cases = (
            {},
            {"version": 2, "fingerprints": {}},
            {"version": 1},
            {"version": 1, "fingerprints": [valid]},
            {"version": 1, "fingerprints": {"not-a-hash": 1}},
            {"version": 1, "fingerprints": {valid.upper(): 1}},
            {"version": 1, "fingerprints": {valid: 0}},
            {"version": 1, "fingerprints": {valid: -1}},
            {"version": 1, "fingerprints": {valid: True}},
            {"version": 1, "fingerprints": {valid: "1"}},
        )
        for baseline in cases:
            with self.subTest(baseline=baseline):
                with self.assertRaises(ValueError):
                    diff_against_baseline([], baseline)

    def test_non_mapping_baseline_is_rejected(self) -> None:
        for baseline in (None, [], "baseline"):
            with self.subTest(baseline=baseline):
                with self.assertRaises(TypeError):
                    diff_against_baseline([], baseline)  # type: ignore[arg-type]

    def test_malformed_current_findings_are_rejected(self) -> None:
        baseline = build_baseline([])
        with self.assertRaises(TypeError):
            diff_against_baseline(None, baseline)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            diff_against_baseline([{"message": "no rule"}], baseline)


if __name__ == "__main__":
    unittest.main()
