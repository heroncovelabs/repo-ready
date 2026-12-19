import copy
import unittest

from repo_ready.legacy_migration_readiness import (
    CHECK_WEIGHTS,
    CRITICALITY_WEIGHTS,
    GRADE_THRESHOLDS,
    SEVERITIES,
    BlockingGap,
    MigrationReadinessReport,
    ServiceReadiness,
    letter_grade,
    score_migration_readiness,
)


def ready_service(name: str = "billing", **overrides: object) -> dict:
    """Return a service that scores 100 and has no gaps."""
    service = {
        "name": name,
        "runtime": "python3.8",
        "target_runtime": "python3.12",
        "owner": "payments",
        "criticality": "medium",
        "characterization_tests": True,
        "breaking_changes": 0,
        "api_compatibility_check": True,
        "traffic_drained": True,
        "owners_signed_off": ["payments"],
        "scheduled_window": True,
        "rollback": {"hook": True, "tested": True},
    }
    service.update(overrides)
    return service


def checks_of(service: ServiceReadiness) -> tuple:
    return tuple(service.checks[check] for check in CHECK_WEIGHTS)


class TestWeightsAndTables(unittest.TestCase):
    def test_check_weights_sum_to_100(self) -> None:
        self.assertEqual(sum(CHECK_WEIGHTS.values()), 100.0)

    def test_every_check_has_a_positive_weight(self) -> None:
        self.assertTrue(all(weight > 0 for weight in CHECK_WEIGHTS.values()))

    def test_criticality_weights_are_ordered(self) -> None:
        self.assertGreater(CRITICALITY_WEIGHTS["critical"], CRITICALITY_WEIGHTS["high"])
        self.assertGreater(CRITICALITY_WEIGHTS["high"], CRITICALITY_WEIGHTS["medium"])
        self.assertGreater(CRITICALITY_WEIGHTS["medium"], CRITICALITY_WEIGHTS["low"])
        self.assertGreater(CRITICALITY_WEIGHTS["low"], 0)

    def test_severities_ordered_most_severe_first(self) -> None:
        self.assertEqual(SEVERITIES, ("critical", "high", "medium", "low"))


class TestLetterGrade(unittest.TestCase):
    def test_threshold_boundaries(self) -> None:
        expected = {90.0: "A", 89.9: "B", 80.0: "B", 79.9: "C", 70.0: "C", 69.9: "D", 60.0: "D", 59.9: "F"}
        for score, grade in expected.items():
            with self.subTest(score=score):
                self.assertEqual(letter_grade(score), grade)

    def test_extremes(self) -> None:
        self.assertEqual(letter_grade(0.0), "F")
        self.assertEqual(letter_grade(100.0), "A")
        self.assertEqual(letter_grade(120.0), "A")

    def test_matches_threshold_table(self) -> None:
        for boundary, grade in GRADE_THRESHOLDS:
            self.assertEqual(letter_grade(boundary), grade)


class TestFullyReadyService(unittest.TestCase):
    def setUp(self) -> None:
        self.report = score_migration_readiness({"services": [ready_service()]})

    def test_report_score_and_ready_flag(self) -> None:
        self.assertIsInstance(self.report, MigrationReadinessReport)
        self.assertEqual(self.report.score, 100.0)
        self.assertEqual(self.report.grade, "A")
        self.assertTrue(self.report.ready)
        self.assertEqual(self.report.gaps, ())
        self.assertEqual(self.report.blocked_services, ())
        self.assertEqual(self.report.ready_services, ("billing",))
        self.assertEqual(self.report.total_weight, CRITICALITY_WEIGHTS["medium"])

    def test_service_earns_full_points_for_every_check(self) -> None:
        service = self.report.service("billing")
        self.assertIsInstance(service, ServiceReadiness)
        self.assertTrue(service.ready)
        self.assertFalse(service.blocked)
        self.assertEqual(service.blocking_checks, ())
        self.assertEqual(service.gaps, ())
        self.assertEqual(service.score, 100.0)
        self.assertEqual(service.grade, "A")
        self.assertEqual(checks_of(service), tuple(CHECK_WEIGHTS.values()))

    def test_service_metadata_is_preserved(self) -> None:
        service = self.report.service("billing")
        self.assertEqual(service.runtime, "python3.8")
        self.assertEqual(service.target_runtime, "python3.12")
        self.assertEqual(service.criticality, "medium")
        self.assertEqual(service.weight, CRITICALITY_WEIGHTS["medium"])

    def test_to_dict_is_json_ready(self) -> None:
        payload = self.report.to_dict()
        self.assertEqual(payload["score"], 100.0)
        self.assertEqual(payload["grade"], "A")
        self.assertTrue(payload["ready"])
        self.assertEqual(payload["blocked_services"], [])
        self.assertEqual(payload["ready_services"], ["billing"])
        self.assertEqual([item["name"] for item in payload["services"]], ["billing"])
        self.assertEqual(payload["gaps"], [])
        self.assertEqual(payload["deprecated_runtimes"], {})
        self.assertEqual(payload["rollback_hooks"], {})


class TestEmptyAndMinimalInventories(unittest.TestCase):
    def test_empty_inventory(self) -> None:
        report = score_migration_readiness({})
        self.assertEqual(report.score, 0.0)
        self.assertEqual(report.grade, "F")
        self.assertFalse(report.ready)
        self.assertEqual(report.services, ())
        self.assertEqual(report.gaps, ())
        self.assertEqual(report.total_weight, 0.0)
        self.assertEqual(report.to_dict()["services"], [])

    def test_none_collections_are_treated_as_empty(self) -> None:
        report = score_migration_readiness(
            {"services": None, "deprecated_runtimes": None, "rollback_hooks": None}
        )
        self.assertEqual(report.services, ())
        self.assertFalse(report.ready)

    def test_unknown_top_level_keys_are_ignored(self) -> None:
        report = score_migration_readiness({"services": [ready_service()], "extra": {"ignored": True}})
        self.assertEqual(report.score, 100.0)

    def test_bare_name_service_defaults(self) -> None:
        report = score_migration_readiness({"services": [{"name": "worker"}]})
        service = report.service("worker")
        self.assertEqual(service.runtime, None)
        self.assertEqual(service.target_runtime, None)
        self.assertEqual(service.criticality, "medium")
        self.assertEqual(service.weight, CRITICALITY_WEIGHTS["medium"])
        self.assertEqual(service.score, 15.0)
        self.assertEqual(service.grade, "F")
        self.assertTrue(service.blocked)
        self.assertEqual(
            service.blocking_checks,
            (
                "api_compatibility",
                "characterization_tests",
                "owners_signed_off",
                "rollback",
                "scheduled_window",
                "traffic_drain",
            ),
        )
        self.assertEqual(len(service.gaps), 6)

    def test_names_are_stripped(self) -> None:
        report = score_migration_readiness({"services": [{"name": "  worker  "}]})
        self.assertEqual([service.name for service in report.services], ["worker"])


class TestCharacterizationTests(unittest.TestCase):
    def test_missing_coverage_scores_zero(self) -> None:
        report = score_migration_readiness({"services": [ready_service(characterization_tests=None)]})
        service = report.service("billing")
        self.assertEqual(service.checks["characterization_tests"], 0.0)
        self.assertIn("characterization_tests", service.blocking_checks)
        gap = next(g for g in report.gaps if g.check == "characterization_tests")
        self.assertEqual(gap.severity, "high")
        self.assertIn("0%", gap.message)

    def test_false_coverage_scores_zero(self) -> None:
        report = score_migration_readiness({"services": [ready_service(characterization_tests=False)]})
        self.assertEqual(report.service("billing").checks["characterization_tests"], 0.0)

    def test_partial_coverage_scales_points(self) -> None:
        report = score_migration_readiness({"services": [ready_service(characterization_tests=0.5)]})
        service = report.service("billing")
        self.assertEqual(service.checks["characterization_tests"], 10.0)
        self.assertEqual(service.score, 90.0)
        self.assertEqual(service.grade, "A")
        gap = next(g for g in report.gaps if g.check == "characterization_tests")
        self.assertEqual(gap.severity, "high")
        self.assertIn("50%", gap.message)

    def test_zero_numeric_coverage_scores_zero(self) -> None:
        report = score_migration_readiness({"services": [ready_service(characterization_tests=0)]})
        self.assertEqual(report.service("billing").checks["characterization_tests"], 0.0)

    def test_full_numeric_coverage_scores_full_points(self) -> None:
        report = score_migration_readiness({"services": [ready_service(characterization_tests=1.0)]})
        self.assertEqual(report.service("billing").score, 100.0)
        self.assertEqual(report.gaps, ())

    def test_out_of_range_coverage_is_rejected(self) -> None:
        for value in (-0.1, 1.1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    score_migration_readiness({"services": [ready_service(characterization_tests=value)]})

    def test_wrong_type_coverage_is_rejected(self) -> None:
        for value in ("yes", [], {}, True if False else float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    score_migration_readiness({"services": [ready_service(characterization_tests=value)]})


class TestApiCompatibility(unittest.TestCase):
    def test_no_breaking_changes_without_check_still_scores_but_reports_gap(self) -> None:
        report = score_migration_readiness({"services": [ready_service(api_compatibility_check=False)]})
        service = report.service("billing")
        self.assertEqual(service.checks["api_compatibility"], 15.0)
        self.assertFalse(service.ready)
        self.assertIn("api_compatibility", service.blocking_checks)
        gap = next(g for g in report.gaps if g.check == "api_compatibility")
        self.assertEqual(gap.severity, "medium")

    def test_missing_check_with_no_breaking_changes_is_a_medium_gap(self) -> None:
        service = {"name": "billing", "api_compatibility_check": None}
        report = score_migration_readiness({"services": [service]})
        gap = next(g for g in report.gaps if g.check == "api_compatibility")
        self.assertEqual(gap.severity, "medium")

    def test_breaking_changes_without_check_score_zero_and_are_critical(self) -> None:
        for breaking in (True, 1, 3, ["remove-v1", "rename-v2"]):
            with self.subTest(breaking=breaking):
                report = score_migration_readiness(
                    {"services": [ready_service(breaking_changes=breaking, api_compatibility_check=False)]}
                )
                service = report.service("billing")
                self.assertEqual(service.checks["api_compatibility"], 0.0)
                gap = next(g for g in report.gaps if g.check == "api_compatibility")
                self.assertEqual(gap.severity, "critical")
                self.assertTrue(service.blocked)

    def test_breaking_changes_covered_by_compatibility_check_score_full(self) -> None:
        for breaking in (True, 2, ["remove-v1"]):
            with self.subTest(breaking=breaking):
                report = score_migration_readiness(
                    {"services": [ready_service(breaking_changes=breaking, api_compatibility_check=True)]}
                )
                service = report.service("billing")
                self.assertEqual(service.checks["api_compatibility"], 15.0)
                self.assertEqual(service.score, 100.0)
                self.assertTrue(service.ready)

    def test_breaking_changes_omitted_without_check_is_a_medium_gap_not_critical(self) -> None:
        report = score_migration_readiness({"services": [ready_service(api_compatibility_check=False)]})
        severities = {gap.check: gap.severity for gap in report.gaps}
        self.assertNotIn("api_compatibility", [g.check for g in report.gaps if g.severity == "critical"])

    def test_breaking_count_message_names_the_count(self) -> None:
        report = score_migration_readiness(
            {"services": [ready_service(breaking_changes=4, api_compatibility_check=False)]}
        )
        gap = next(g for g in report.gaps if g.check == "api_compatibility")
        self.assertIn("4", gap.message)

    def test_false_breaking_changes_is_zero(self) -> None:
        report = score_migration_readiness({"services": [ready_service(breaking_changes=False)]})
        self.assertEqual(report.service("billing").checks["api_compatibility"], 15.0)

    def test_negative_breaking_count_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            score_migration_readiness({"services": [ready_service(breaking_changes=-1)]})

    def test_bad_breaking_changes_type_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            score_migration_readiness({"services": [ready_service(breaking_changes="many")]})


class TestRollback(unittest.TestCase):
    def test_no_rollback_scores_zero_and_is_critical(self) -> None:
        for service in (
            {"name": "billing", "rollback": None},
            {"name": "billing", "rollback": False},
            {"name": "billing", "rollback": {}},
            {"name": "billing", "rollback": {"hook": False, "tested": True}},
            {"name": "billing", "rollback_hook": False},
        ):
            with self.subTest(service=service):
                report = score_migration_readiness({"services": [service]})
                readiness = report.service("billing")
                self.assertEqual(readiness.checks["rollback"], 0.0)
                gap = next(g for g in report.gaps if g.check == "rollback")
                self.assertEqual(gap.severity, "critical")

    def test_untested_rollback_scores_half_and_is_medium(self) -> None:
        for service in (
            {"name": "billing", "rollback": {"hook": True, "tested": False}},
            {"name": "billing", "rollback": {"hook": True}},
            {"name": "billing", "rollback": True},
            {"name": "billing", "rollback_hook": True},
        ):
            with self.subTest(service=service):
                report = score_migration_readiness({"services": [service]})
                readiness = report.service("billing")
                self.assertEqual(readiness.checks["rollback"], 10.0)
                gap = next(g for g in report.gaps if g.check == "rollback")
                self.assertEqual(gap.severity, "medium")

    def test_tested_rollback_scores_full(self) -> None:
        for service in (
            {"name": "billing", "rollback": {"hook": True, "tested": True}},
            {"name": "billing", "rollback_hook": True, "rollback_tested": True},
        ):
            with self.subTest(service=service):
                report = score_migration_readiness({"services": [service]})
                readiness = report.service("billing")
                self.assertEqual(readiness.checks["rollback"], 20.0)
                self.assertNotIn("rollback", readiness.blocking_checks)

    def test_flat_rollback_fields_match_mapping(self) -> None:
        mapping_report = score_migration_readiness(
            {"services": [ready_service(rollback={"hook": True, "tested": False})]}
        )
        flat_report = score_migration_readiness(
            {"services": [ready_service(rollback=None, rollback_hook=True, rollback_tested=False)]}
        )
        self.assertEqual(mapping_report.service("billing").score, flat_report.service("billing").score)
        self.assertEqual(mapping_report.gaps, flat_report.gaps)

    def test_bad_rollback_type_is_rejected(self) -> None:
        for value in ("yes", 1, ["hook"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    score_migration_readiness({"services": [ready_service(rollback=value)]})

    def test_bad_rollback_mapping_field_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            score_migration_readiness(
                {"services": [ready_service(rollback={"hook": "yes", "tested": True})]}
            )
        with self.assertRaises(TypeError):
            score_migration_readiness(
                {"services": [ready_service(rollback={"hook": True, "tested": "yes"})]}
            )


class TestTrafficDrain(unittest.TestCase):
    def test_missing_traffic_is_a_high_gap(self) -> None:
        report = score_migration_readiness({"services": [ready_service(traffic_drained=None)]})
        service = report.service("billing")
        self.assertEqual(service.checks["traffic_drain"], 0.0)
        gap = next(g for g in report.gaps if g.check == "traffic_drain")
        self.assertEqual(gap.severity, "high")

    def test_false_traffic_is_a_high_gap(self) -> None:
        report = score_migration_readiness({"services": [ready_service(traffic_drained=False)]})
        self.assertEqual(report.service("billing").checks["traffic_drain"], 0.0)

    def test_percentage_scales_points(self) -> None:
        report = score_migration_readiness({"services": [ready_service(traffic_drained=40)]})
        service = report.service("billing")
        self.assertAlmostEqual(service.checks["traffic_drain"], 6.0)
        self.assertEqual(service.score, 91.0)
        gap = next(g for g in report.gaps if g.check == "traffic_drain")
        self.assertEqual(gap.severity, "medium")
        self.assertIn("60%", gap.message)

    def test_full_percentage_scores_full(self) -> None:
        report = score_migration_readiness({"services": [ready_service(traffic_drained=100)]})
        self.assertEqual(report.service("billing").checks["traffic_drain"], 15.0)
        self.assertEqual(report.gaps, ())

    def test_out_of_range_traffic_is_rejected(self) -> None:
        for value in (-1, 101):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    score_migration_readiness({"services": [ready_service(traffic_drained=value)]})

    def test_wrong_type_traffic_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            score_migration_readiness({"services": [ready_service(traffic_drained="most")]})


class TestOwnerSignoff(unittest.TestCase):
    def test_missing_signoff_is_a_high_gap(self) -> None:
        report = score_migration_readiness({"services": [ready_service(owners_signed_off=None)]})
        service = report.service("billing")
        self.assertEqual(service.checks["owners_signed_off"], 0.0)
        gap = next(g for g in report.gaps if g.check == "owners_signed_off")
        self.assertEqual(gap.severity, "high")

    def test_false_signoff_scores_zero(self) -> None:
        report = score_migration_readiness({"services": [ready_service(owners_signed_off=False)]})
        self.assertEqual(report.service("billing").checks["owners_signed_off"], 0.0)

    def test_owner_string_counts_as_signoff(self) -> None:
        report = score_migration_readiness({"services": [ready_service(owners_signed_off="payments")]})
        self.assertEqual(report.service("billing").checks["owners_signed_off"], 20.0)

    def test_single_auditor_string(self) -> None:
        report = score_migration_readiness({"services": [ready_service(owners_signed_off="auditor")]})
        self.assertEqual(report.service("billing").checks["owners_signed_off"], 20.0)

    def test_wrong_auditor_string_does_not_sign_off(self) -> None:
        report = score_migration_readiness({"services": [ready_service(owners_signed_off="someone-else")]})
        self.assertEqual(report.service("billing").checks["owners_signed_off"], 0.0)

    def test_partial_required_signoffs(self) -> None:
        service = ready_service(
            owner="payments",
            required_signoffs=["payments", "sre", "security"],
            owners_signed_off=["payments", "security"],
        )
        report = score_migration_readiness({"services": [service]})
        readiness = report.service("billing")
        self.assertAlmostEqual(readiness.checks["owners_signed_off"], 20.0 * 2 / 3, places=4)
        self.assertEqual(readiness.score, 93.3)
        gap = next(g for g in report.gaps if g.check == "owners_signed_off")
        self.assertEqual(gap.severity, "high")
        self.assertIn("67%", gap.message)

    def test_all_required_signoffs_clear_without_owner(self) -> None:
        service = {"name": "billing", "required_signoffs": ["sre"], "owners_signed_off": ["sre"]}
        report = score_migration_readiness({"services": [service]})
        self.assertEqual(report.service("billing").checks["owners_signed_off"], 20.0)
        self.assertNotIn("owners_signed_off", report.service("billing").blocking_checks)

    def test_empty_required_signoffs_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            score_migration_readiness({"services": [ready_service(required_signoffs=[])]})

    def test_malformed_required_signoffs_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            score_migration_readiness({"services": [ready_service(required_signoffs="payments")]})
        with self.assertRaises(TypeError):
            score_migration_readiness({"services": [ready_service(required_signoffs=[1])]})
        with self.assertRaises(ValueError):
            score_migration_readiness({"services": [ready_service(required_signoffs=["  "])]})

    def test_malformed_signoffs_list_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            score_migration_readiness({"services": [ready_service(owners_signed_off={"payments": True})]})
        with self.assertRaises(TypeError):
            score_migration_readiness({"services": [ready_service(owners_signed_off=[1])]})
        with self.assertRaises(ValueError):
            score_migration_readiness({"services": [ready_service(owners_signed_off=[""])]})

    def test_bad_owner_type_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            score_migration_readiness({"services": [ready_service(owner=7)]})


class TestScheduledWindow(unittest.TestCase):
    def test_missing_window_is_a_low_gap(self) -> None:
        report = score_migration_readiness({"services": [ready_service(scheduled_window=None)]})
        service = report.service("billing")
        self.assertEqual(service.checks["scheduled_window"], 0.0)
        self.assertEqual(service.score, 90.0)
        self.assertEqual(service.grade, "A")
        gap = next(g for g in report.gaps if g.check == "scheduled_window")
        self.assertEqual(gap.severity, "low")

    def test_false_window_scores_zero(self) -> None:
        report = score_migration_readiness({"services": [ready_service(scheduled_window=False)]})
        self.assertEqual(report.service("billing").checks["scheduled_window"], 0.0)

    def test_non_boolean_window_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            score_migration_readiness({"services": [ready_service(scheduled_window="tomorrow")]})


class TestGapOrdering(unittest.TestCase):
    def test_gaps_are_ordered_by_severity_then_service_then_check(self) -> None:
        first = {
            "name": "alpha",
            "breaking_changes": 1,
            "api_compatibility_check": False,
            "characterization_tests": False,
            "traffic_drained": 0,
            "owners_signed_off": False,
            "rollback": None,
            "scheduled_window": False,
            "api_compatibility_check": False,
        }
        second = {
            "name": "beta",
            "api_compatibility_check": False,
            "characterization_tests": 0.5,
            "traffic_drained": 50,
            "owners_signed_off": False,
            "rollback": {"hook": True, "tested": False},
            "scheduled_window": False,
        }
        report = score_migration_readiness({"services": [second, first]})
        severity_rank = {severity: rank for rank, severity in enumerate(SEVERITIES)}
        keys = [(severity_rank[gap.severity], gap.service) for gap in report.gaps]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(report.gaps[0].service, "alpha")
        self.assertEqual(report.gaps[0].severity, "critical")

        # Ties on severity and service follow the fixed check order.
        alpha_high = [gap.check for gap in report.gaps if gap.service == "alpha" and gap.severity == "high"]
        self.assertEqual(
            alpha_high,
            ["characterization_tests", "traffic_drain", "owners_signed_off"],
        )
        alpha_medium = [gap.check for gap in report.gaps if gap.service == "alpha" and gap.severity == "medium"]
        self.assertEqual(alpha_medium, [])
        alpha_critical = [gap.check for gap in report.gaps if gap.service == "alpha" and gap.severity == "critical"]
        self.assertEqual(alpha_critical, ["api_compatibility", "rollback"])
        alpha_low = [gap.check for gap in report.gaps if gap.service == "alpha" and gap.severity == "low"]
        self.assertEqual(alpha_low, ["scheduled_window"])

    def test_gaps_by_severity_groups_in_order(self) -> None:
        service = {
            "name": "alpha",
            "breaking_changes": 1,
            "characterization_tests": False,
            "traffic_drained": 0,
            "owners_signed_off": False,
            "rollback": {"hook": True, "tested": False},
            "scheduled_window": False,
        }
        report = score_migration_readiness({"services": [service]})
        grouped = report.gaps_by_severity()
        self.assertEqual(list(grouped), ["critical", "high", "medium", "low"])
        self.assertEqual([gap.check for gap in grouped["critical"]], ["api_compatibility"])
        self.assertEqual(
            [gap.check for gap in grouped["high"]],
            ["characterization_tests", "traffic_drain", "owners_signed_off"],
        )
        self.assertEqual([gap.check for gap in grouped["medium"]], ["rollback"])
        self.assertEqual([gap.check for gap in grouped["low"]], ["scheduled_window"])

    def test_every_gap_carries_remediation_and_to_dict(self) -> None:
        report = score_migration_readiness({"services": [{"name": "alpha"}]})
        for gap in report.gaps:
            self.assertIsInstance(gap, BlockingGap)
            payload = gap.to_dict()
            self.assertEqual(payload["service"], "alpha")
            self.assertEqual(payload["check"], gap.check)
            self.assertEqual(payload["severity"], gap.severity)
            self.assertTrue(payload["message"])
            self.assertTrue(payload["remediation"])
            self.assertEqual(set(payload), {"service", "check", "severity", "message", "remediation"})


class TestServiceScoringCombinations(unittest.TestCase):
    def test_each_check_contributes_independently(self) -> None:
        base = score_migration_readiness({"services": [ready_service()]}).service("billing")
        cases = [
            ("characterization_tests", {"characterization_tests": False}, 0.0),
            ("api_compatibility", {"breaking_changes": 1, "api_compatibility_check": False}, 0.0),
            ("rollback", {"rollback": None}, 0.0),
            ("traffic_drain", {"traffic_drained": False}, 0.0),
            ("owners_signed_off", {"owners_signed_off": False}, 0.0),
            ("scheduled_window", {"scheduled_window": False}, 0.0),
        ]
        for check, overrides, expected in cases:
            with self.subTest(check=check):
                report = score_migration_readiness({"services": [ready_service(**overrides)]})
                service = report.service("billing")
                self.assertEqual(service.checks[check], expected)
                self.assertEqual(service.score, round(base.score - CHECK_WEIGHTS[check], 1))

    def test_half_points_case(self) -> None:
        service = ready_service(
            characterization_tests=0.5,
            breaking_changes=2,
            api_compatibility_check=False,
            rollback={"hook": True, "tested": False},
            traffic_drained=50,
            owners_signed_off=False,
            scheduled_window=False,
        )
        report = score_migration_readiness({"services": [service]})
        readiness = report.service("billing")
        self.assertEqual(
            readiness.checks,
            {
                "characterization_tests": 10.0,
                "api_compatibility": 0.0,
                "rollback": 10.0,
                "traffic_drain": 7.5,
                "owners_signed_off": 0.0,
                "scheduled_window": 0.0,
            },
        )
        self.assertEqual(readiness.score, 27.5)
        self.assertEqual(readiness.grade, "F")
        self.assertEqual(
            readiness.blocking_checks,
            (
                "api_compatibility",
                "characterization_tests",
                "owners_signed_off",
                "rollback",
                "scheduled_window",
                "traffic_drain",
            ),
        )

    def test_ready_requires_every_check_full(self) -> None:
        service = ready_service(scheduled_window=False)
        report = score_migration_readiness({"services": [service]})
        self.assertFalse(report.service("billing").ready)
        self.assertTrue(report.service("billing").blocked)
        self.assertFalse(report.ready)

    def test_service_to_dict(self) -> None:
        report = score_migration_readiness({"services": [ready_service(characterization_tests=0.25)]})
        payload = report.service("billing").to_dict()
        self.assertEqual(payload["name"], "billing")
        self.assertEqual(payload["runtime"], "python3.8")
        self.assertEqual(payload["target_runtime"], "python3.12")
        self.assertEqual(payload["criticality"], "medium")
        self.assertEqual(payload["weight"], CRITICALITY_WEIGHTS["medium"])
        self.assertEqual(payload["score"], 85.0)
        self.assertEqual(payload["grade"], "B")
        self.assertFalse(payload["ready"])
        self.assertTrue(payload["blocked"])
        self.assertEqual(payload["blocking_checks"], ["characterization_tests"])
        self.assertEqual(payload["checks"]["characterization_tests"], 5.0)
        self.assertEqual([gap["check"] for gap in payload["gaps"]], ["characterization_tests"])

    def test_service_lookup_raises_for_unknown_name(self) -> None:
        report = score_migration_readiness({"services": [ready_service()]})
        with self.assertRaises(KeyError):
            report.service("missing")


class TestWeightsAndOverallScore(unittest.TestCase):
    def test_criticality_sets_weight(self) -> None:
        for criticality, weight in CRITICALITY_WEIGHTS.items():
            with self.subTest(criticality=criticality):
                report = score_migration_readiness(
                    {"services": [ready_service(criticality=criticality)]}
                )
                self.assertEqual(report.service("billing").weight, weight)
                self.assertEqual(report.service("billing").criticality, criticality)
                self.assertEqual(report.total_weight, weight)

    def test_criticality_is_case_insensitive(self) -> None:
        report = score_migration_readiness({"services": [ready_service(criticality="CRITICAL")]})
        self.assertEqual(report.service("billing").criticality, "critical")
        self.assertEqual(report.service("billing").weight, CRITICALITY_WEIGHTS["critical"])

    def test_unknown_criticality_falls_back_to_default_weight(self) -> None:
        report = score_migration_readiness({"services": [ready_service(criticality="exotic")]})
        self.assertEqual(report.service("billing").weight, CRITICALITY_WEIGHTS["medium"])

    def test_explicit_weight_overrides_criticality(self) -> None:
        report = score_migration_readiness(
            {"services": [ready_service(criticality="critical", weight=0.5)]}
        )
        self.assertEqual(report.service("billing").weight, 0.5)
        self.assertEqual(report.total_weight, 0.5)

    def test_invalid_weight_is_rejected(self) -> None:
        for value in (0, -1, float("inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    score_migration_readiness({"services": [ready_service(weight=value)]})
        for value in (True, "2"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    score_migration_readiness({"services": [ready_service(weight=value)]})

    def test_overall_score_is_weighted_mean(self) -> None:
        strong = ready_service("billing", criticality="critical")
        weak = ready_service("search", criticality="low", scheduled_window=False, rollback=None)
        # search: 100 - 10 (window) - 20 (rollback) = 70
        report = score_migration_readiness({"services": [weak, strong]})
        expected = (100.0 * 4.0 + 70.0 * 1.0) / 5.0
        self.assertEqual(report.score, expected)
        self.assertEqual(report.total_weight, 5.0)

    def test_overall_score_is_rounded_to_one_decimal(self) -> None:
        first = ready_service("a", criticality="low")  # weight 1, score 100
        second = ready_service("b", criticality="high", scheduled_window=False)  # weight 3, score 90
        report = score_migration_readiness({"services": [first, second]})
        self.assertEqual(report.score, round((100.0 * 1 + 90.0 * 3) / 4, 1))

    def test_rounding_edge(self) -> None:
        services = [
            ready_service("a", criticality="critical", characterization_tests=1 / 3),
            ready_service("b", criticality="critical", characterization_tests=2 / 3),
            ready_service("c", criticality="critical", characterization_tests=1.0),
        ]
        report = score_migration_readiness({"services": services})
        self.assertEqual(report.score, 93.3)
        self.assertEqual(report.score, round(report.score, 1))
        self.assertEqual(report.grade, "A")

    def test_services_are_sorted_by_name(self) -> None:
        report = score_migration_readiness(
            {"services": [ready_service("zeta"), ready_service("alpha"), ready_service("mu")]}
        )
        self.assertEqual([service.name for service in report.services], ["alpha", "mu", "zeta"])

    def test_blocked_and_ready_service_lists_are_sorted(self) -> None:
        report = score_migration_readiness(
            {
                "services": [
                    ready_service("z-ready"),
                    ready_service("a-blocked", scheduled_window=False),
                    ready_service("b-ready"),
                    ready_service("c-blocked", rollback=None),
                ]
            }
        )
        self.assertEqual(report.ready_services, ("b-ready", "z-ready"))
        self.assertEqual(report.blocked_services, ("a-blocked", "c-blocked"))

    def test_report_grade_matches_score(self) -> None:
        report = score_migration_readiness(
            {"services": [ready_service("a", scheduled_window=False, rollback=None)]}
        )
        self.assertEqual(report.score, 70.0)
        self.assertEqual(report.grade, "C")


class TestDependencyPropagation(unittest.TestCase):
    def test_dependent_of_blocked_service_is_blocked_with_depends_on_gap(self) -> None:
        report = score_migration_readiness(
            {
                "services": [
                    ready_service("database", rollback=None),
                    ready_service("api", depends_on=["database"]),
                ]
            }
        )
        api = report.service("api")
        self.assertFalse(api.ready)
        self.assertTrue(api.blocked)
        self.assertIn("depends_on", api.blocking_checks)
        # Inheriting a dependency gap does not change the service's own score.
        self.assertEqual(api.score, 100.0)
        self.assertEqual(api.grade, "A")
        gap = next(g for g in api.gaps if g.check == "depends_on")
        self.assertEqual(gap.severity, "high")
        self.assertIn("database", gap.message)
        self.assertEqual(report.blocked_services, ("api", "database"))
        self.assertEqual(report.ready_services, ())

    def test_dependency_propagation_is_transitive(self) -> None:
        report = score_migration_readiness(
            {
                "services": [
                    {"name": "base", "rollback": None},
                    {"name": "middle", "depends_on": ["base"]},
                    {"name": "top", "depends_on": ["middle"]},
                ]
            }
        )
        self.assertTrue(report.service("middle").blocked)
        self.assertTrue(report.service("top").blocked)
        gap = next(g for g in report.service("top").gaps if g.check == "depends_on")
        self.assertIn("middle", gap.message)

    def test_dependency_propagation_includes_inherited_services(self) -> None:
        report = score_migration_readiness(
            {
                "services": [
                    ready_service("base", rollback=None),
                    ready_service("middle", depends_on=["base"]),
                    ready_service("top", depends_on=["middle"]),
                ]
            }
        )
        self.assertIn("middle", report.service("top").gaps[-1].message)
        self.assertTrue(report.service("middle").blocked)
        self.assertTrue(report.service("top").blocked)

    def test_ready_service_dependency_does_not_block(self) -> None:
        report = score_migration_readiness(
            {
                "services": [
                    ready_service("database"),
                    ready_service("api", depends_on=["database"]),
                ]
            }
        )
        self.assertTrue(report.ready)
        self.assertEqual(report.blocked_services, ())
        self.assertEqual(report.ready_services, ("api", "database"))

    def test_duplicate_dependencies_are_counted_once(self) -> None:
        report = score_migration_readiness(
            {
                "services": [
                    ready_service("base", rollback=None),
                    ready_service("app", depends_on=["base", "base", " base "]),
                ]
            }
        )
        depends_on_gaps = [gap for gap in report.service("app").gaps if gap.check == "depends_on"]
        self.assertEqual(len(depends_on_gaps), 1)

    def test_dependency_cycle_without_other_blockers_is_allowed(self) -> None:
        report = score_migration_readiness(
            {
                "services": [
                    ready_service("a", depends_on=["b"]),
                    ready_service("b", depends_on=["a"]),
                ]
            }
        )
        self.assertTrue(report.ready)
        self.assertEqual(report.blocked_services, ())

    def test_dependency_cycle_propagates_when_one_member_is_blocked(self) -> None:
        report = score_migration_readiness(
            {
                "services": [
                    ready_service("a", depends_on=["b"], rollback=None),
                    ready_service("b", depends_on=["a"]),
                ]
            }
        )
        self.assertTrue(report.service("a").blocked)
        self.assertTrue(report.service("b").blocked)
        self.assertIn("depends_on", report.service("b").blocking_checks)

    def test_dependency_cycle_inherits_block_from_member(self) -> None:
        report = score_migration_readiness(
            {
                "services": [
                    ready_service("base", rollback=None),
                    ready_service("a", depends_on=["b", "base"]),
                    ready_service("b", depends_on=["a"]),
                ]
            }
        )
        self.assertIn("depends_on", report.service("a").blocking_checks)
        self.assertIn("depends_on", report.service("b").blocking_checks)

    def test_unknown_dependency_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            score_migration_readiness({"services": [{"name": "app", "depends_on": ["ghost"]}]})

    def test_malformed_dependencies_are_rejected(self) -> None:
        for value in ("base", [1], [""]):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    score_migration_readiness({"services": [{"name": "app", "depends_on": value}]})

    def test_depends_on_gap_is_located_after_service_gaps_of_same_severity(self) -> None:
        report = score_migration_readiness(
            {
                "services": [
                    ready_service("base", rollback=None),
                    ready_service("app", depends_on=["base"], scheduled_window=False),
                ]
            }
        )
        app_gaps = [gap for gap in report.gaps if gap.service == "app"]
        self.assertEqual([gap.check for gap in app_gaps], ["depends_on", "scheduled_window"])


class TestDeprecatedRuntimes(unittest.TestCase):
    def test_runtime_records_are_normalized(self) -> None:
        report = score_migration_readiness(
            {
                "services": [ready_service("billing")],
                "deprecated_runtimes": [
                    {
                        "name": "python3.8",
                        "eol_date": "2024-10-07",
                        "migrated": False,
                        "services": ["billing", " billing "],
                    }
                ],
            }
        )
        self.assertEqual(
            report.deprecated_runtimes,
            {
                "python3.8": {
                    "eol_date": "2024-10-07",
                    "migrated": False,
                    "services": ["billing"],
                    "active": True,
                }
            },
        )
        self.assertFalse(report.ready)

    def test_migrated_runtime_is_not_active(self) -> None:
        report = score_migration_readiness(
            {
                "services": [ready_service("billing")],
                "deprecated_runtimes": [
                    {"name": "python3.8", "eol_date": "2024-10-07", "migrated": True, "services": ["billing"]}
                ],
            }
        )
        runtime = report.deprecated_runtimes["python3.8"]
        self.assertTrue(runtime["migrated"])
        self.assertFalse(runtime["active"])
        self.assertTrue(report.ready)

    def test_runtime_without_services_is_not_active(self) -> None:
        report = score_migration_readiness(
            {
                "services": [ready_service("billing")],
                "deprecated_runtimes": [{"name": "node16", "eol_date": "2023-09-11"}],
            }
        )
        runtime = report.deprecated_runtimes["node16"]
        self.assertEqual(runtime["services"], [])
        self.assertFalse(runtime["active"])
        self.assertTrue(report.ready)

    def test_missing_eol_date_is_none(self) -> None:
        report = score_migration_readiness(
            {"services": [], "deprecated_runtimes": [{"name": "node16"}]}
        )
        self.assertIsNone(report.deprecated_runtimes["node16"]["eol_date"])

    def test_runtime_service_names_are_sorted(self) -> None:
        report = score_migration_readiness(
            {
                "services": [ready_service("b"), ready_service("a")],
                "deprecated_runtimes": [{"name": "py", "services": ["b", "a"]}],
            }
        )
        self.assertEqual(report.deprecated_runtimes["py"]["services"], ["a", "b"])

    def test_duplicate_runtime_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            score_migration_readiness(
                {"deprecated_runtimes": [{"name": "py"}, {"name": "py"}]}
            )

    def test_invalid_eol_date_is_rejected(self) -> None:
        for value in ("2024-13-01", "yesterday"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    score_migration_readiness({"deprecated_runtimes": [{"name": "py", "eol_date": value}]})
        with self.assertRaises(TypeError):
            score_migration_readiness({"deprecated_runtimes": [{"name": "py", "eol_date": 20241007}]})

    def test_unknown_service_reference_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            score_migration_readiness(
                {
                    "services": [ready_service("billing")],
                    "deprecated_runtimes": [{"name": "py", "services": ["ghost"]}],
                }
            )

    def test_malformed_runtime_collection_is_rejected(self) -> None:
        for value in ("py", {"name": "py"}, [1]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    score_migration_readiness({"deprecated_runtimes": value})
        with self.assertRaises(ValueError):
            score_migration_readiness({"deprecated_runtimes": [{"name": "  "}]})

    def test_runtime_fields_are_validated(self) -> None:
        with self.assertRaises(TypeError):
            score_migration_readiness({"deprecated_runtimes": [{"name": "py", "migrated": "yes"}]})
        with self.assertRaises(TypeError):
            score_migration_readiness({"deprecated_runtimes": [{"name": "py", "services": "billing"}]})
        with self.assertRaises(TypeError):
            score_migration_readiness({"deprecated_runtimes": [{"name": "py", "services": [1]}]})
        with self.assertRaises(ValueError):
            score_migration_readiness({"deprecated_runtimes": [{"name": "py", "services": [" "]}]})


class TestRollbackHookInventory(unittest.TestCase):
    def test_tested_hook_supplies_rollback_for_service(self) -> None:
        report = score_migration_readiness(
            {
                "services": [{"name": "billing", "rollback": None}],
                "rollback_hooks": [{"name": "restore-db", "service": "billing", "tested": True}],
            }
        )
        service = report.service("billing")
        self.assertEqual(service.checks["rollback"], 20.0)
        self.assertNotIn("rollback", service.blocking_checks)
        self.assertEqual(report.rollback_hooks, {"restore-db": {"service": "billing", "tested": True}})

    def test_untested_hook_gives_half_credit(self) -> None:
        report = score_migration_readiness(
            {
                "services": [{"name": "billing", "rollback": None}],
                "rollback_hooks": [{"name": "restore-db", "service": "billing"}],
            }
        )
        service = report.service("billing")
        self.assertEqual(service.checks["rollback"], 10.0)
        gap = next(g for g in report.gaps if g.check == "rollback")
        self.assertEqual(gap.severity, "medium")
        self.assertEqual(report.rollback_hooks["restore-db"]["tested"], False)

    def test_mixed_hooks_use_tested_one(self) -> None:
        report = score_migration_readiness(
            {
                "services": [{"name": "billing", "rollback": None}],
                "rollback_hooks": [
                    {"name": "a", "service": "billing", "tested": False},
                    {"name": "b", "service": "billing", "tested": True},
                ],
            }
        )
        self.assertEqual(report.service("billing").checks["rollback"], 20.0)

    def test_hook_cannot_override_explicit_no_hook_on_service(self) -> None:
        report = score_migration_readiness(
            {
                "services": [{"name": "billing", "rollback": {"hook": False, "tested": False}}],
                "rollback_hooks": [{"name": "restore-db", "service": "billing", "tested": True}],
            }
        )
        self.assertEqual(report.service("billing").checks["rollback"], 0.0)

    def test_hook_with_hook_false_is_ignored(self) -> None:
        report = score_migration_readiness(
            {
                "services": [{"name": "billing", "rollback": None}],
                "rollback_hooks": [{"name": "r", "service": "billing", "hook": False, "tested": True}],
            }
        )
        self.assertEqual(report.service("billing").checks["rollback"], 0.0)

    def test_hooks_only_apply_to_their_service(self) -> None:
        report = score_migration_readiness(
            {
                "services": [{"name": "billing"}, {"name": "search"}],
                "rollback_hooks": [{"name": "r", "service": "billing", "tested": True}],
            }
        )
        self.assertEqual(report.service("billing").checks["rollback"], 20.0)
        self.assertEqual(report.service("search").checks["rollback"], 0.0)

    def test_hooks_are_sorted_in_report(self) -> None:
        report = score_migration_readiness(
            {
                "services": [ready_service("billing")],
                "rollback_hooks": [
                    {"name": "z-hook", "service": "billing", "tested": True},
                    {"name": "a-hook", "service": "billing"},
                ],
            }
        )
        self.assertEqual(list(report.rollback_hooks), ["a-hook", "z-hook"])
        self.assertEqual(list(report.to_dict()["rollback_hooks"]), ["a-hook", "z-hook"])

    def test_duplicate_hook_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            score_migration_readiness(
                {
                    "services": [ready_service("billing")],
                    "rollback_hooks": [
                        {"name": "r", "service": "billing"},
                        {"name": "r", "service": "billing"},
                    ],
                }
            )

    def test_hook_referencing_unknown_service_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            score_migration_readiness(
                {"services": [ready_service("billing")], "rollback_hooks": [{"name": "r", "service": "ghost"}]}
            )

    def test_malformed_hooks_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            score_migration_readiness(
                {"services": [ready_service("billing")], "rollback_hooks": [{"name": "r"}]}
            )
        with self.assertRaises(TypeError):
            score_migration_readiness(
                {
                    "services": [ready_service("billing")],
                    "rollback_hooks": [{"name": "r", "service": "billing", "tested": "yes"}],
                }
            )
        for value in ("hooks", {"name": "r"}, [1]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    score_migration_readiness(
                        {"services": [ready_service("billing")], "rollback_hooks": value}
                    )
        with self.assertRaises(ValueError):
            score_migration_readiness({"rollback_hooks": [{"name": " ", "service": "x"}]})


class TestInputValidation(unittest.TestCase):
    def test_inventory_must_be_a_mapping(self) -> None:
        for value in (None, [], "services", 3):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    score_migration_readiness(value)  # type: ignore[arg-type]

    def test_services_must_be_a_list_of_mappings(self) -> None:
        for value in ("billing", {"name": "billing"}, [1]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    score_migration_readiness({"services": value})

    def test_service_name_is_required_and_unique(self) -> None:
        for value in (None, 1, "  "):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    score_migration_readiness({"services": [{"name": value}]})
        with self.assertRaises(ValueError):
            score_migration_readiness({"services": [{"name": "a"}, {"name": " a "}]})

    def test_text_fields_must_be_strings(self) -> None:
        for field in ("runtime", "target_runtime", "criticality"):
            with self.subTest(field=field):
                with self.assertRaises(TypeError):
                    score_migration_readiness({"services": [{"name": "a", field: 1}]})

    def test_blank_text_fields_become_none(self) -> None:
        report = score_migration_readiness(
            {"services": [{"name": "a", "runtime": "  ", "target_runtime": ""}]}
        )
        service = report.service("a")
        self.assertIsNone(service.runtime)
        self.assertIsNone(service.target_runtime)


class TestDeterminism(unittest.TestCase):
    def make_inventory(self) -> dict:
        return {
            "services": [
                ready_service("billing", criticality="critical"),
                ready_service(
                    "search",
                    criticality="low",
                    characterization_tests=0.5,
                    breaking_changes=2,
                    api_compatibility_check=False,
                    rollback={"hook": True, "tested": False},
                    traffic_drained=50,
                    owners_signed_off=["someone"],
                    scheduled_window=False,
                    depends_on=["billing"],
                ),
                ready_service("legacy-api", rollback=None, depends_on=["search"]),
                ready_service("web", owners_signed_off=False, traffic_drained=0),
            ],
            "deprecated_runtimes": [
                {"name": "python3.8", "eol_date": "2024-10-07", "services": ["search", "web"]},
                {"name": "node16", "eol_date": "2023-09-11", "migrated": True, "services": ["web"]},
            ],
            "rollback_hooks": [
                {"name": "search-restore", "service": "search", "tested": False},
                {"name": "web-restore", "service": "web", "tested": False},
            ],
        }

    def reverse_inventory(self) -> dict:
        inventory = self.make_inventory()
        inventory["services"] = [
            {**service, "depends_on": list(reversed(service.get("depends_on", ())))}
            if isinstance(service.get("depends_on"), list)
            else dict(service)
            for service in reversed(inventory["services"])
        ]
        for runtime in inventory["deprecated_runtimes"]:
            runtime["services"] = list(reversed(runtime.get("services", ())))
        inventory["deprecated_runtimes"].reverse()
        inventory["rollback_hooks"].reverse()
        return inventory

    def test_input_order_does_not_change_results(self) -> None:
        first = score_migration_readiness(self.make_inventory())
        second = score_migration_readiness(self.reverse_inventory())
        self.assertEqual(first.score, second.score)
        self.assertEqual(first.grade, second.grade)
        self.assertEqual(first.ready, second.ready)
        self.assertEqual(first.services, second.services)
        self.assertEqual(first.gaps, second.gaps)
        self.assertEqual(first.deprecated_runtimes, second.deprecated_runtimes)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_repeated_calls_are_identical(self) -> None:
        inventory = self.make_inventory()
        first = score_migration_readiness(inventory).to_dict()
        second = score_migration_readiness(inventory).to_dict()
        self.assertEqual(first, second)

    def test_scoring_does_not_mutate_input(self) -> None:
        inventory = self.make_inventory()
        snapshot = copy.deepcopy(inventory)
        score_migration_readiness(inventory)
        self.assertEqual(inventory, snapshot)

    def test_to_dict_is_detached_from_report(self) -> None:
        report = score_migration_readiness(self.make_inventory())
        payload = report.to_dict()
        payload["services"][0]["name"] = "mutated"
        payload["deprecated_runtimes"]["python3.8"]["migrated"] = True
        self.assertNotEqual(report.services[0].name, "mutated")
        self.assertFalse(report.deprecated_runtimes["python3.8"]["migrated"])


class TestScoringBounds(unittest.TestCase):
    def test_all_scores_are_within_0_to_100(self) -> None:
        variants = [
            {},
            {"characterization_tests": 0.5},
            {"traffic_drained": 37.5},
            {"owners_signed_off": ["payments"]},
            {"rollback": {"hook": True, "tested": False}},
            {"breaking_changes": 3},
        ]
        for overrides in variants:
            with self.subTest(overrides=overrides):
                report = score_migration_readiness({"services": [runtime_service := ready_service(**overrides)]})
                service = report.service(runtime_service["name"])
                self.assertGreaterEqual(report.score, 0.0)
                self.assertLessEqual(report.score, 100.0)
                self.assertGreaterEqual(service.score, 0.0)
                self.assertLessEqual(service.score, 100.0)
                for points in service.checks.values():
                    self.assertGreaterEqual(points, 0.0)

    def test_zero_score_inventory(self) -> None:
        report = score_migration_readiness({"services": [{"name": "empty"}]})
        self.assertEqual(report.score, 15.0)
        self.assertEqual(report.grade, "F")
        self.assertFalse(report.ready)


class TestScoreIndependenceAcrossServices(unittest.TestCase):
    def test_one_services_gaps_do_not_change_another_services_score(self) -> None:
        alone = score_migration_readiness({"services": [ready_service("billing")]})
        paired = score_migration_readiness(
            {"services": [ready_service("billing"), ready_service("search", rollback=None)]}
        )
        self.assertEqual(alone.service("billing").score, paired.service("billing").score)
        self.assertTrue(paired.service("billing").ready)

    def test_report_score_equal_weight_average(self) -> None:
        high_score = ready_service("a", criticality="low")  # 100
        low_score = ready_service("b", criticality="low", rollback=None, scheduled_window=False)  # 70
        report = score_migration_readiness({"services": [high_score, low_score]})
        self.assertEqual(report.score, 85.0)
        self.assertEqual(report.grade, "B")


if __name__ == "__main__":
    unittest.main()
