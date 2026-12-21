import unittest

from repo_ready.ontology_utils_contradiction_detector import (
    SIGNATURE,
    Contradiction,
    PolicyClaim,
    claim_from_mapping,
    detect_contradictions,
    render_contradictions,
)


def claim(
    claim_id: str,
    value: str,
    valid_from: int,
    valid_until: int | None = None,
    *,
    subject_key: str = "branch-protection:main",
    active: bool = True,
) -> PolicyClaim:
    return PolicyClaim(
        claim_id=claim_id,
        subject_key=subject_key,
        value=value,
        valid_from=valid_from,
        valid_until=valid_until,
        active=active,
    )


class TestDetectContradictions(unittest.TestCase):
    def test_empty_input_has_no_contradictions(self) -> None:
        self.assertEqual(detect_contradictions([]), [])

    def test_overlapping_conflicting_claims_are_reported(self) -> None:
        result = detect_contradictions([claim("b", "required", 0, 10), claim("a", "optional", 5, 20)])
        self.assertEqual(
            result,
            [
                Contradiction(
                    subject_key="branch-protection:main",
                    first_claim_id="a",
                    second_claim_id="b",
                    first_value="optional",
                    second_value="required",
                    overlap_start=5,
                    overlap_end=10,
                )
            ],
        )

    def test_same_value_does_not_conflict(self) -> None:
        self.assertEqual(detect_contradictions([claim("a", "on", 0, 10), claim("b", "on", 0, 10)]), [])

    def test_touching_windows_do_not_overlap(self) -> None:
        self.assertEqual(detect_contradictions([claim("a", "on", 0, 10), claim("b", "off", 10, 20)]), [])

    def test_disjoint_windows_do_not_overlap(self) -> None:
        self.assertEqual(detect_contradictions([claim("a", "on", 0, 5), claim("b", "off", 7)]), [])

    def test_open_ended_windows_overlap_forever(self) -> None:
        (item,) = detect_contradictions([claim("a", "on", 3), claim("b", "off", 8)])
        self.assertEqual((item.overlap_start, item.overlap_end), (8, None))

    def test_open_ended_and_bounded_window(self) -> None:
        (item,) = detect_contradictions([claim("a", "on", 0), claim("b", "off", 4, 9)])
        self.assertEqual((item.overlap_start, item.overlap_end), (4, 9))

    def test_inactive_claims_are_ignored(self) -> None:
        claims = [claim("a", "on", 0, 10), claim("b", "off", 0, 10, active=False)]
        self.assertEqual(detect_contradictions(claims), [])

    def test_different_subject_keys_do_not_conflict(self) -> None:
        claims = [claim("a", "on", 0, subject_key="x"), claim("b", "off", 0, subject_key="y")]
        self.assertEqual(detect_contradictions(claims), [])

    def test_subject_keys_are_normalized(self) -> None:
        claims = [claim("a", "on", 0, subject_key=" Branch:Main "), claim("b", "off", 0, subject_key="branch:main")]
        (item,) = detect_contradictions(claims)
        self.assertEqual(item.subject_key, "branch:main")

    def test_values_compare_exactly(self) -> None:
        self.assertEqual(len(detect_contradictions([claim("a", "On", 0), claim("b", "on", 0)])), 1)

    def test_all_pairs_reported_in_deterministic_order(self) -> None:
        claims = [
            claim("c", "x", 0, subject_key="zeta"),
            claim("b", "y", 0, subject_key="zeta"),
            claim("a", "z", 0, subject_key="zeta"),
            claim("d", "on", 0, subject_key="alpha"),
            claim("e", "off", 0, subject_key="alpha"),
        ]
        pairs = [(c.subject_key, c.first_claim_id, c.second_claim_id) for c in detect_contradictions(claims)]
        self.assertEqual(
            pairs,
            [("alpha", "d", "e"), ("zeta", "a", "b"), ("zeta", "a", "c"), ("zeta", "b", "c")],
        )
        self.assertEqual(detect_contradictions(reversed(claims)), detect_contradictions(claims))

    def test_accepts_generator_input(self) -> None:
        result = detect_contradictions(c for c in [claim("a", "on", 0), claim("b", "off", 0)])
        self.assertEqual(len(result), 1)

    def test_duplicate_claim_ids_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate claim_id"):
            detect_contradictions([claim("a", "on", 0), claim("a", "off", 5)])

    def test_duplicate_ids_rejected_even_when_inactive(self) -> None:
        with self.assertRaises(ValueError):
            detect_contradictions([claim("a", "on", 0), claim("a", "on", 0, active=False)])

    def test_non_claim_items_rejected(self) -> None:
        with self.assertRaises(TypeError):
            detect_contradictions([{"claim_id": "a"}])  # type: ignore[list-item]

    def test_to_dict(self) -> None:
        (item,) = detect_contradictions([claim("a", "on", 0), claim("b", "off", 2, 6)])
        self.assertEqual(
            item.to_dict(),
            {
                "subject_key": "branch-protection:main",
                "first_claim_id": "a",
                "second_claim_id": "b",
                "first_value": "on",
                "second_value": "off",
                "overlap_start": 2,
                "overlap_end": 6,
            },
        )


class TestPolicyClaimValidation(unittest.TestCase):
    def test_empty_claim_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            claim("  ", "on", 0)

    def test_empty_subject_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            claim("a", "on", 0, subject_key="")

    def test_non_string_fields_rejected(self) -> None:
        with self.assertRaises(TypeError):
            PolicyClaim(claim_id=1, subject_key="k", value="v", valid_from=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            PolicyClaim(claim_id="a", subject_key="k", value=3, valid_from=0)  # type: ignore[arg-type]

    def test_non_int_bounds_rejected(self) -> None:
        with self.assertRaises(TypeError):
            claim("a", "on", 1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            claim("a", "on", True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            claim("a", "on", 0, "10")  # type: ignore[arg-type]

    def test_empty_or_inverted_window_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "valid_until"):
            claim("a", "on", 5, 5)
        with self.assertRaises(ValueError):
            claim("a", "on", 5, 1)

    def test_non_bool_active_rejected(self) -> None:
        with self.assertRaises(TypeError):
            claim("a", "on", 0, active=1)  # type: ignore[arg-type]

    def test_empty_value_allowed(self) -> None:
        self.assertEqual(claim("a", "", 0).value, "")


class TestClaimFromMapping(unittest.TestCase):
    def test_builds_claim_with_defaults(self) -> None:
        result = claim_from_mapping({"claim_id": "a", "subject_key": "k", "value": "v", "valid_from": 0})
        self.assertEqual(result, PolicyClaim("a", "k", "v", 0, None, True))

    def test_builds_claim_with_optional_keys(self) -> None:
        result = claim_from_mapping(
            {"claim_id": "a", "subject_key": "k", "value": "v", "valid_from": 0, "valid_until": 4, "active": False}
        )
        self.assertEqual(result, PolicyClaim("a", "k", "v", 0, 4, False))

    def test_missing_keys_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing required keys: value, valid_from"):
            claim_from_mapping({"claim_id": "a", "subject_key": "k"})

    def test_unknown_keys_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown keys: valid_to"):
            claim_from_mapping({"claim_id": "a", "subject_key": "k", "value": "v", "valid_from": 0, "valid_to": 3})

    def test_non_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            claim_from_mapping(["a"])  # type: ignore[arg-type]


class TestRenderContradictions(unittest.TestCase):
    def test_render_without_contradictions(self) -> None:
        self.assertEqual(
            render_contradictions([], "private repo"),
            "Graded policy contradiction report (private repo)\n"
            "No contradicting active policy claims found.\n"
            f"-- {SIGNATURE}\n",
        )

    def test_render_with_contradictions(self) -> None:
        items = detect_contradictions(
            [claim("a", "on", 0), claim("b", "off", 2, 6), claim("c", "on", 1, subject_key="k")]
        )
        self.assertEqual(
            render_contradictions(items),
            "Graded policy contradiction report (public repo)\n"
            "1 contradicting claim pair(s) found:\n"
            "- branch-protection:main: a='on' vs b='off' overlap [2, 6)\n"
            "-- The Ormas team\n",
        )

    def test_render_open_ended_overlap(self) -> None:
        items = detect_contradictions([claim("a", "on", 0), claim("b", "off", 3)])
        self.assertIn("overlap [3, open)", render_contradictions(items))

    def test_render_rejects_unknown_repo_kind(self) -> None:
        with self.assertRaises(ValueError):
            render_contradictions([], "shared repo")


if __name__ == "__main__":
    unittest.main()
