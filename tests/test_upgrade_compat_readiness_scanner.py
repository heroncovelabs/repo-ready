import dataclasses
import unittest

from repo_ready.upgrade_compat_readiness_scanner import (
    DriftFinding,
    PinSpec,
    python_satisfies,
    scan_readiness,
)


def pins(*rows: tuple[str, str, str]) -> list[PinSpec]:
    return [PinSpec(name, pinned, target) for name, pinned, target in rows]


def kinds(findings: list[DriftFinding]) -> list[tuple[str, str]]:
    return [(finding.name, finding.kind) for finding in findings]


class TestModels(unittest.TestCase):
    def test_pin_spec_fields(self) -> None:
        pin = PinSpec("httpx", "0.25.0", "0.27.0")
        self.assertEqual(pin.name, "httpx")
        self.assertEqual(pin.pinned_version, "0.25.0")
        self.assertEqual(pin.target_version, "0.27.0")

    def test_drift_finding_fields(self) -> None:
        finding = DriftFinding("httpx", "minor_drift", "httpx: 0.25.0 -> 0.27.0")
        self.assertEqual(finding.name, "httpx")
        self.assertEqual(finding.kind, "minor_drift")
        self.assertEqual(finding.detail, "httpx: 0.25.0 -> 0.27.0")

    def test_models_are_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            PinSpec("httpx", "0.25.0", "0.27.0").name = "other"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            DriftFinding("httpx", "minor_drift", "").kind = "major_drift"  # type: ignore[misc]


class TestNoDrift(unittest.TestCase):
    def test_identical_versions_produce_no_findings(self) -> None:
        self.assertEqual(
            scan_readiness(pins(("httpx", "0.27.0", "0.27.0"), ("boto3", "1.34.5", "1.34.5"))),
            [],
        )

    def test_missing_components_count_as_zero(self) -> None:
        self.assertEqual(scan_readiness(pins(("requests", "2.31", "2.31.0"))), [])
        self.assertEqual(scan_readiness(pins(("requests", "2", "2.0.0"))), [])

    def test_non_release_suffixes_are_ignored(self) -> None:
        self.assertEqual(scan_readiness(pins(("fastapi", "0.110.1", "0.110.1.post1"))), [])
        self.assertEqual(scan_readiness(pins(("fastapi", "0.110.1rc2", "0.110.1-dev"))), [])

    def test_python_compatible_produces_no_findings(self) -> None:
        findings = scan_readiness([], declared_requires_python=">=3.11", target_python="3.12")
        self.assertEqual(findings, [])


class TestDriftKinds(unittest.TestCase):
    def test_major_drift(self) -> None:
        findings = scan_readiness(pins(("pydantic", "1.10.14", "2.7.0")))
        self.assertEqual(kinds(findings), [("pydantic", "major_drift")])
        self.assertIn("1.10.14", findings[0].detail)
        self.assertIn("2.7.0", findings[0].detail)

    def test_minor_drift(self) -> None:
        findings = scan_readiness(pins(("httpx", "0.25.2", "0.27.0")))
        self.assertEqual(kinds(findings), [("httpx", "minor_drift")])

    def test_patch_drift(self) -> None:
        findings = scan_readiness(pins(("httpx", "0.27.0", "0.27.3")))
        self.assertEqual(kinds(findings), [("httpx", "patch_drift")])

    def test_each_pin_reports_its_own_kind(self) -> None:
        findings = scan_readiness(
            pins(
                ("pydantic", "1.10.14", "2.7.0"),
                ("httpx", "0.25.2", "0.27.0"),
                ("requests", "2.31.0", "2.31.1"),
            )
        )
        self.assertEqual(
            kinds(findings),
            [
                ("httpx", "minor_drift"),
                ("pydantic", "major_drift"),
                ("requests", "patch_drift"),
            ],
        )

    def test_unparseable_versions_are_skipped(self) -> None:
        findings = scan_readiness(
            pins(("broken", "not-a-version", "2.0.0"), ("unknown", "", "1.0.0"))
        )
        self.assertEqual(findings, [])


class TestPythonCompatibility(unittest.TestCase):
    def test_target_below_requires_python_minimum_is_drift(self) -> None:
        findings = scan_readiness(
            [], declared_requires_python=">=3.11", target_python="3.10"
        )
        self.assertEqual(kinds(findings), [("python", "python_drift")])
        self.assertIn("3.10", findings[0].detail)
        self.assertIn(">=3.11", findings[0].detail)

    def test_target_above_requires_python_maximum_is_drift(self) -> None:
        findings = scan_readiness(
            [], declared_requires_python=">=3.11,<3.13", target_python="3.13"
        )
        self.assertEqual(kinds(findings), [("python", "python_drift")])

    def test_target_excluded_by_negated_clause_is_drift(self) -> None:
        findings = scan_readiness(
            [], declared_requires_python=">=3.11,!=3.12.*", target_python="3.12.4"
        )
        self.assertEqual(kinds(findings), [("python", "python_drift")])

    def test_target_at_upper_boundary_is_compatible(self) -> None:
        findings = scan_readiness(
            [], declared_requires_python=">=3.11,<3.13", target_python="3.12.9"
        )
        self.assertEqual(findings, [])

    def test_missing_declared_or_target_skips_python_check(self) -> None:
        self.assertEqual(scan_readiness([], declared_requires_python=">=3.13"), [])
        self.assertEqual(scan_readiness([], target_python="3.10"), [])
        self.assertEqual(scan_readiness([]), [])

    def test_unparseable_requires_python_yields_no_finding(self) -> None:
        self.assertEqual(
            scan_readiness([], declared_requires_python="3.x", target_python="3.10"), []
        )

    def test_python_satisfies_helper(self) -> None:
        self.assertTrue(python_satisfies("3.12", ">=3.11"))
        self.assertFalse(python_satisfies("3.10", ">=3.11"))
        self.assertTrue(python_satisfies("3.11.9", "~=3.11.2"))
        self.assertFalse(python_satisfies("3.12.0", "~=3.11.2"))
        self.assertTrue(python_satisfies("3.11", "==3.11.*"))
        self.assertIsNone(python_satisfies("3.x", ">=3.11"))
        self.assertIsNone(python_satisfies("3.12", ">=three"))


class TestSortOrder(unittest.TestCase):
    def test_sorted_by_name_then_kind(self) -> None:
        findings = scan_readiness(
            [
                PinSpec("zeta", "1.0.0", "1.0.1"),
                PinSpec("alpha", "0.1.0", "0.2.0"),
                PinSpec("alpha", "1.0.0", "2.0.0"),
                PinSpec("python", "1.0.0", "1.0.0"),
                PinSpec("python", "1.0.0", "1.0.1"),
            ],
            declared_requires_python=">=3.13",
            target_python="3.10",
        )
        self.assertEqual(
            kinds(findings),
            [
                ("alpha", "major_drift"),
                ("alpha", "minor_drift"),
                ("python", "patch_drift"),
                ("python", "python_drift"),
                ("zeta", "patch_drift"),
            ],
        )

    def test_order_is_independent_of_input_order(self) -> None:
        rows = [
            ("zeta", "1.0.0", "1.0.1"),
            ("alpha", "0.1.0", "0.2.0"),
            ("alpha", "1.0.0", "2.0.0"),
            ("mid", "3.2.0", "3.2.5"),
        ]
        forward = scan_readiness(pins(*rows), declared_requires_python=">=3.11", target_python="3.10")
        backward = scan_readiness(pins(*reversed(rows)), declared_requires_python=">=3.11", target_python="3.10")
        self.assertEqual(forward, backward)
        self.assertEqual(
            kinds(forward),
            [
                ("alpha", "major_drift"),
                ("alpha", "minor_drift"),
                ("mid", "patch_drift"),
                ("python", "python_drift"),
                ("zeta", "patch_drift"),
            ],
        )


class TestEmptyInputs(unittest.TestCase):
    def test_empty_pin_list(self) -> None:
        self.assertEqual(scan_readiness([]), [])

    def test_empty_iterator_is_accepted(self) -> None:
        self.assertEqual(scan_readiness(iter(())), [])

    def test_empty_inputs_with_python_scalars(self) -> None:
        self.assertEqual(scan_readiness([], None, None), [])


if __name__ == "__main__":
    unittest.main()
