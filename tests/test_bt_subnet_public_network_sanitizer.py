from __future__ import annotations

import json
import unittest

from repo_ready.bt_subnet_public_network_sanitizer import (
    CAPACITY_BANDS,
    CLIENT_RESERVE,
    COMPONENTS,
    ESTIMATOR_INTERNAL,
    INVALID_VALUE,
    PER_MINER,
    SIGNATURE,
    STATUSES,
    UNLISTED_FIELD,
    Finding,
    is_public_safe,
    render_public_json,
    sanitize_status,
    verify_public_payload,
)

ADDRESS = "5" + "F" * 47


def clean_payload() -> dict[str, object]:
    return {
        "status": "operational",
        "capacity": "high",
        "updated_at": "2026-01-31T12:00:00Z",
        "components": [{"name": name, "status": "operational"} for name in COMPONENTS],
        "signed_by": SIGNATURE,
    }


def categories(payload: object) -> set[str]:
    return {finding.category for finding in verify_public_payload(payload)}


class TestVerify(unittest.TestCase):
    def test_clean_payload_has_no_findings(self) -> None:
        self.assertEqual(verify_public_payload(clean_payload()), ())
        self.assertTrue(is_public_safe(clean_payload()))

    def test_every_allowed_choice_is_accepted(self) -> None:
        for status in STATUSES:
            for capacity in CAPACITY_BANDS:
                self.assertTrue(is_public_safe({"status": status, "capacity": capacity}))

    def test_sensitive_keys_are_labelled(self) -> None:
        cases = {
            PER_MINER: ("miner_counts", "perMinerCount", "minercount", "UIDs", "hotkey", ADDRESS),
            CLIENT_RESERVE: ("client_reserves", "clientReserve", "margin", "escrow", "balance"),
            ESTIMATOR_INTERNAL: ("estimator", "estimated_jobs", "weights", "posterior", "prior"),
        }
        for category, keys in cases.items():
            for key in keys:
                with self.subTest(key=key):
                    payload = {**clean_payload(), key: 7}
                    self.assertEqual(categories(payload), {UNLISTED_FIELD, category})

    def test_nested_leaks_are_found(self) -> None:
        payload = {**clean_payload(), "extra": [{"deeper": {"reserve": 1, "note": "miner 4: 9"}}]}
        self.assertEqual(categories(payload), {UNLISTED_FIELD, CLIENT_RESERVE, PER_MINER})

    def test_sensitive_text_in_listed_field_is_labelled(self) -> None:
        payload = {**clean_payload(), "capacity": "estimator says high"}
        self.assertEqual(
            verify_public_payload(payload),
            (Finding("$.capacity", ESTIMATOR_INTERNAL), Finding("$.capacity", INVALID_VALUE)),
        )

    def test_raw_counts_are_never_accepted(self) -> None:
        for payload in (
            {**clean_payload(), "capacity": 128},
            {**clean_payload(), "counts": {"7": 3}},
            {**clean_payload(), "components": [{"name": "Graded", "status": "outage", "count": 3}]},
        ):
            self.assertFalse(is_public_safe(payload))

    def test_findings_do_not_repeat_input(self) -> None:
        payload = {**clean_payload(), ADDRESS: {"reserve_4211": "4211"}}
        text = repr(verify_public_payload(payload))
        self.assertNotIn(ADDRESS, text)
        self.assertNotIn("4211", text)

    def test_findings_are_sorted_and_independent_of_key_order(self) -> None:
        payload = {**clean_payload(), "weights": 1, "miners": 2}
        reversed_payload = dict(reversed(list(payload.items())))
        findings = verify_public_payload(payload)
        self.assertEqual(findings, tuple(sorted(findings)))
        self.assertEqual(findings, verify_public_payload(reversed_payload))

    def test_invalid_values(self) -> None:
        cases = {
            "status": ("Operational", "", None, 1, ["operational"]),
            "capacity": ("42", None),
            "updated_at": ("2026-02-30T00:00:00Z", "2026-01-31", "2026-01-31T12:00:00Z\n", 0),
            "signed_by": ("someone else",),
            "components": ("public repo", None, {}),
        }
        for field, values in cases.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    payload = {**clean_payload(), field: value}
                    self.assertIn(Finding(f"$.{field}", INVALID_VALUE), verify_public_payload(payload))

    def test_invalid_components(self) -> None:
        entry = {"name": "public repo", "status": "operational"}
        payload = {"status": "operational", "components": [entry, entry, "x", {}]}
        self.assertEqual(
            [finding.path for finding in verify_public_payload(payload)],
            ["$.components[1].name", "$.components[2]", "$.components[3].name", "$.components[3].status"],
        )

    def test_missing_status_and_non_mapping(self) -> None:
        self.assertEqual(verify_public_payload({}), (Finding("$.status", INVALID_VALUE),))
        for payload in (None, 3, "operational", [clean_payload()]):
            self.assertIn(Finding("$", INVALID_VALUE), verify_public_payload(payload))

    def test_non_string_keys_are_unlisted(self) -> None:
        self.assertEqual(categories({"status": "outage", 7: 3}), {UNLISTED_FIELD})

    def test_cyclic_and_deep_input_terminates(self) -> None:
        cycle: dict[str, object] = {}
        cycle["self"] = cycle
        deep: list[object] = []
        for _ in range(5000):
            deep = [deep]
        for value in (cycle, deep):
            self.assertEqual(categories({"status": "outage", "extra": value}), {UNLISTED_FIELD})


class TestSanitize(unittest.TestCase):
    def test_clean_payload_round_trips(self) -> None:
        self.assertEqual(sanitize_status(clean_payload()), clean_payload())

    def test_sensitive_and_unlisted_data_is_removed(self) -> None:
        payload = {
            **clean_payload(),
            "miner_counts": {ADDRESS: 4211},
            "client_reserve": 4212,
            "estimator": {"weights": [4213]},
            "components": [{"name": "Graded", "status": "degraded", "miners": 4214}],
        }
        public = sanitize_status(payload)
        self.assertTrue(is_public_safe(public))
        self.assertEqual(public["components"], [{"name": "Graded", "status": "degraded"}])
        text = json.dumps(public)
        for secret in (ADDRESS, "4211", "4212", "4213", "4214", "miner", "reserve", "estimator"):
            self.assertNotIn(secret, text)

    def test_invalid_optional_values_are_dropped(self) -> None:
        payload = {
            "status": "maintenance",
            "capacity": 9,
            "updated_at": "yesterday",
            "components": [{"name": "other", "status": "outage"}, {"name": "Graded"}, None],
            "signed_by": "someone else",
        }
        self.assertEqual(sanitize_status(payload), {"status": "maintenance", "signed_by": SIGNATURE})

    def test_components_are_ordered_and_keep_worst_status(self) -> None:
        entries = [
            {"name": "Graded", "status": "operational"},
            {"name": "public repo", "status": "outage"},
            {"name": "public repo", "status": "operational"},
        ]
        expected = [
            {"name": "public repo", "status": "outage"},
            {"name": "Graded", "status": "operational"},
        ]
        for ordering in (entries, entries[::-1]):
            public = sanitize_status({"status": "degraded", "components": ordering})
            self.assertEqual(public["components"], expected)

    def test_input_is_not_mutated(self) -> None:
        payload = {**clean_payload(), "reserve": 1}
        sanitize_status(payload)
        self.assertEqual(payload, {**clean_payload(), "reserve": 1})

    def test_string_subclass_is_rejected(self) -> None:
        class Sneaky(str):
            pass

        with self.assertRaises(ValueError):
            sanitize_status({"status": Sneaky("outage")})

    def test_non_mapping_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            sanitize_status(["operational"])  # type: ignore[arg-type]

    def test_bad_status_raises_without_echoing_it(self) -> None:
        for payload in ({}, {"status": "reserve 4211"}):
            with self.assertRaises(ValueError) as caught:
                sanitize_status(payload)
            self.assertNotIn("4211", str(caught.exception))

    def test_render_is_deterministic_json(self) -> None:
        payload = clean_payload()
        text = render_public_json(payload)
        self.assertEqual(text, render_public_json(dict(reversed(list(payload.items())))))
        self.assertEqual(json.loads(text), payload)
        self.assertTrue(text.endswith("\n"))


if __name__ == "__main__":
    unittest.main()
