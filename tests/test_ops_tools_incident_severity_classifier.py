import json
import unittest

from repo_ready.ops_tools_incident_severity_classifier import (
    Incident,
    RepoKind,
    Severity,
    classify,
    classify_all,
    render_json,
    render_markdown,
)


def record(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "incident_id": "inc-1",
        "customer_impact": "none",
        "data_integrity": "intact",
        "consensus_risk": "none",
        "repo_kind": "private repo",
    }
    base.update(overrides)
    return base


def incident(**overrides: object) -> Incident:
    return Incident.from_dict(record(**overrides))


class TestDimensions(unittest.TestCase):
    def assert_grades(self, field: str, expected: dict[str, Severity]) -> None:
        for value, severity in expected.items():
            with self.subTest(field=field, value=value):
                result = classify(incident(**{field: value}))
                self.assertEqual(result.severity, severity)
                drivers = () if severity is Severity.SEV4 else (field,)
                self.assertEqual(result.drivers, drivers)

    def test_customer_impact(self) -> None:
        self.assert_grades(
            "customer_impact",
            {
                "none": Severity.SEV4,
                "degraded": Severity.SEV3,
                "partial_outage": Severity.SEV2,
                "full_outage": Severity.SEV1,
            },
        )

    def test_data_integrity(self) -> None:
        self.assert_grades(
            "data_integrity",
            {
                "intact": Severity.SEV4,
                "at_risk": Severity.SEV2,
                "corrupted": Severity.SEV1,
                "lost": Severity.SEV1,
            },
        )

    def test_consensus_risk(self) -> None:
        self.assert_grades(
            "consensus_risk",
            {
                "none": Severity.SEV4,
                "reduced_redundancy": Severity.SEV3,
                "quorum_at_risk": Severity.SEV2,
                "diverged": Severity.SEV1,
            },
        )

    def test_most_severe_dimension_wins(self) -> None:
        result = classify(
            incident(
                customer_impact="degraded",
                data_integrity="at_risk",
                consensus_risk="diverged",
            )
        )
        self.assertEqual(result.severity, Severity.SEV1)
        self.assertEqual(result.drivers, ("consensus_risk",))
        self.assertEqual(result.customer_grade, Severity.SEV3)
        self.assertEqual(result.data_grade, Severity.SEV2)

    def test_tied_dimensions_are_all_drivers(self) -> None:
        result = classify(
            incident(
                customer_impact="partial_outage",
                data_integrity="at_risk",
                consensus_risk="quorum_at_risk",
            )
        )
        self.assertEqual(result.drivers, ("customer_impact", "data_integrity", "consensus_risk"))


class TestAdjustments(unittest.TestCase):
    def grade(self, impact: str, percent: int = 0, workaround: bool = False) -> Severity:
        return classify(
            incident(
                customer_impact=impact,
                affected_percent=percent,
                workaround_available=workaround,
            )
        ).severity

    def test_broad_impact_threshold(self) -> None:
        self.assertEqual(self.grade("degraded", 49), Severity.SEV3)
        self.assertEqual(self.grade("degraded", 50), Severity.SEV2)
        self.assertEqual(self.grade("partial_outage", 49), Severity.SEV2)
        self.assertEqual(self.grade("partial_outage", 50), Severity.SEV1)

    def test_workaround_lowers_one_level(self) -> None:
        self.assertEqual(self.grade("degraded", workaround=True), Severity.SEV4)
        self.assertEqual(self.grade("partial_outage", workaround=True), Severity.SEV3)

    def test_broad_impact_and_workaround_cancel(self) -> None:
        self.assertEqual(self.grade("partial_outage", 100, True), Severity.SEV2)

    def test_full_outage_and_no_impact_are_not_adjusted(self) -> None:
        self.assertEqual(self.grade("full_outage", 1, True), Severity.SEV1)
        self.assertEqual(self.grade("none", 100), Severity.SEV4)

    def test_workaround_never_lowers_data_or_consensus(self) -> None:
        for field, value in (("data_integrity", "lost"), ("consensus_risk", "diverged")):
            with self.subTest(field=field):
                result = classify(incident(workaround_available=True, **{field: value}))
                self.assertEqual(result.severity, Severity.SEV1)

    def test_repo_kind_does_not_change_severity(self) -> None:
        public = classify(incident(repo_kind="public repo", data_integrity="at_risk"))
        private = classify(incident(repo_kind="private repo", data_integrity="at_risk"))
        self.assertEqual(public.severity, private.severity)
        self.assertIs(public.repo_kind, RepoKind.PUBLIC)
        self.assertIs(private.repo_kind, RepoKind.PRIVATE)


class TestValidation(unittest.TestCase):
    def test_invalid_values_rejected(self) -> None:
        cases = {
            "incident_id": ("", "a|b", "a\nb", "inc-1\n", 7),
            "customer_impact": ("outage", "", None),
            "data_integrity": ("unknown",),
            "consensus_risk": ("split",),
            "repo_kind": ("internal",),
            "affected_percent": (-1, 101, 50.0, True, "50"),
            "workaround_available": (1, "no", None),
        }
        for field, values in cases.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        incident(**{field: value})

    def test_missing_fields_rejected(self) -> None:
        for field in record():
            with self.subTest(field=field):
                partial = record()
                del partial[field]
                with self.assertRaisesRegex(ValueError, f"missing field.*{field}"):
                    Incident.from_dict(partial)

    def test_unknown_fields_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown field.*extra"):
            incident(extra=1)

    def test_non_object_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be an object"):
            Incident.from_dict(["inc-1"])  # type: ignore[arg-type]


class TestBatchAndRendering(unittest.TestCase):
    def batch(self) -> list[Incident]:
        return [
            incident(incident_id="c"),
            incident(incident_id="b", data_integrity="lost", repo_kind="public repo"),
            incident(incident_id="a"),
        ]

    def test_sorted_by_severity_then_id_regardless_of_input_order(self) -> None:
        results = classify_all(self.batch())
        self.assertEqual([r.incident_id for r in results], ["b", "a", "c"])
        self.assertEqual(results, classify_all(reversed(self.batch())))

    def test_duplicate_ids_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate incident_id: inc-1"):
            classify_all([incident(), incident(data_integrity="lost")])

    def test_json(self) -> None:
        document = json.loads(render_json(classify_all(self.batch())))
        self.assertEqual(document["signed_by"], "The Ormas team")
        self.assertEqual(
            document["incidents"][0],
            {
                "incident_id": "b",
                "repo_kind": "public repo",
                "severity": "SEV1",
                "grades": {
                    "customer_impact": "SEV4",
                    "data_integrity": "SEV1",
                    "consensus_risk": "SEV4",
                },
                "drivers": ["data_integrity"],
            },
        )

    def test_markdown(self) -> None:
        self.assertEqual(
            render_markdown(classify_all(self.batch())),
            "# Graded incident severity\n"
            "\n"
            "| Incident | Repo | Severity | Drivers |\n"
            "| --- | --- | --- | --- |\n"
            "| b | public repo | SEV1 | data_integrity |\n"
            "| a | private repo | SEV4 | none |\n"
            "| c | private repo | SEV4 | none |\n"
            "\n"
            "The Ormas team\n",
        )


if __name__ == "__main__":
    unittest.main()
