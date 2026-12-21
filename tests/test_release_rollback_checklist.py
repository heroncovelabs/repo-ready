import unittest
from typing import Any

from repo_ready.release_rollback_checklist import RollbackChecklist, render_rollback_checklist

DIGEST = "sha256:" + "a" * 64


def release(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "version": "1.4.0",
        "artifact_digest": DIGEST,
        "schema_migrations": [{"name": "0042_add_index", "reversible": True, "rollback_tested": True}],
        "feature_flags": [{"name": "new_checkout", "disable_verified": True}],
        "data_backfills": [{"name": "fill_totals", "state": "completed", "reversible": True}],
    }
    record.update(overrides)
    return record


def outcomes(record: dict[str, Any], section: str) -> list[tuple[str, str, str]]:
    items = RollbackChecklist.from_release(record).items
    return [(item.name, item.status, item.reason) for item in items if item.section == section]


class TestRendering(unittest.TestCase):
    def test_ready_release_renders_exactly(self) -> None:
        expected = f"""\
Release rollback checklist: 1.4.0

Release:
  [READY] version - 1.4.0 is valid SemVer
  [READY] artifact digest - {DIGEST}

Schema migrations:
  [READY] 0042_add_index - reversible and rollback tested

Feature flags:
  [READY] new_checkout - disabling verified

Data backfills:
  [READY] fill_totals - completed and reversible

Go/no-go rules:
  1. GO only when no item is BLOCKED; a single BLOCKED item means NO-GO.
  2. The version must be valid SemVer and the artifact digest a sha256 or sha512 digest.
  3. An applied schema migration must be reversible and have a tested rollback.
  4. An enabled feature flag must have a verified way to disable it.
  5. A completed data backfill must be reversible or have a verified backup; a running one blocks.
  6. A section may be N/A only when declared as an empty list; an omitted section blocks.

Summary: 5 ready, 0 blocked, 0 not applicable
Decision: GO
"""
        self.assertEqual(render_rollback_checklist(release()), expected)

    def test_list_order_does_not_change_output(self) -> None:
        flags = [{"name": "b"}, {"name": "a", "disable_verified": True}, {}, {"name": "c", "enabled": False}]
        forward = render_rollback_checklist(release(feature_flags=flags))
        backward = render_rollback_checklist(release(feature_flags=tuple(reversed(flags))))
        self.assertEqual(forward, backward)

    def test_empty_sections_are_not_applicable_and_go(self) -> None:
        checklist = RollbackChecklist.from_release(
            release(schema_migrations=[], feature_flags=[], data_backfills=[])
        )
        self.assertTrue(checklist.go)
        self.assertEqual([item.status for item in checklist.items], ["READY", "READY", "N/A", "N/A", "N/A"])
        self.assertIn("Summary: 2 ready, 0 blocked, 3 not applicable\n", checklist.render())

    def test_empty_record_is_no_go(self) -> None:
        checklist = RollbackChecklist.from_release({})
        self.assertIsNone(checklist.version)
        self.assertEqual(len(checklist.blockers), 5)
        text = checklist.render()
        self.assertTrue(text.startswith("Release rollback checklist: (unknown version)\n"))
        self.assertTrue(text.endswith("Decision: NO-GO\n"))

    def test_one_blocker_means_no_go(self) -> None:
        checklist = RollbackChecklist.from_release(release(feature_flags=[{"name": "x"}]))
        self.assertEqual(checklist.decision, "NO-GO")
        self.assertEqual([item.name for item in checklist.blockers], ["x"])
        self.assertEqual(checklist.to_dict()["decision"], "NO-GO")

    def test_non_mapping_release_is_rejected(self) -> None:
        for value in (None, [], "1.0.0"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                render_rollback_checklist(value)

    def test_checklist_without_items_is_no_go(self) -> None:
        self.assertFalse(RollbackChecklist(version=None, items=()).go)


class TestRules(unittest.TestCase):
    def test_version_and_digest(self) -> None:
        for field, values in (
            ("version", (None, 1, "1.4", "v1.4.0", "1.4.0\n")),
            ("artifact_digest", (None, 1, "", "a" * 64, "sha256:abc", "sha256:" + "A" * 64, DIGEST + "\n")),
        ):
            for value in values:
                with self.subTest(field=field, value=value):
                    checklist = RollbackChecklist.from_release(release(**{field: value}))
                    self.assertEqual(len(checklist.blockers), 1)

    def test_sha512_digest_is_accepted(self) -> None:
        self.assertTrue(RollbackChecklist.from_release(release(artifact_digest="sha512:" + "0" * 128)).go)

    def test_schema_migrations(self) -> None:
        record = release(
            schema_migrations=[
                {"name": "a", "applied": False},
                {"name": "b", "rollback_tested": True},
                {"name": "c", "reversible": True},
                {"name": "d", "reversible": "yes", "rollback_tested": True},
                {"name": "e", "applied": "no", "reversible": True, "rollback_tested": True},
            ]
        )
        self.assertEqual(
            outcomes(record, "Schema migrations"),
            [
                ("a", "N/A", "not applied"),
                ("b", "BLOCKED", "not confirmed reversible"),
                ("c", "BLOCKED", "rollback not tested"),
                ("d", "BLOCKED", "not confirmed reversible"),
                ("e", "BLOCKED", "applied must be true or false"),
            ],
        )

    def test_feature_flags(self) -> None:
        record = release(
            feature_flags=[
                {"name": "a", "enabled": False},
                {"name": "b", "disable_verified": 1},
                {"name": "c", "enabled": None},
            ]
        )
        self.assertEqual(
            outcomes(record, "Feature flags"),
            [
                ("a", "N/A", "not enabled"),
                ("b", "BLOCKED", "disabling not verified"),
                ("c", "BLOCKED", "enabled must be true or false"),
            ],
        )

    def test_data_backfills(self) -> None:
        record = release(
            data_backfills=[
                {"name": "a", "state": "not_started"},
                {"name": "b", "state": "running", "reversible": True},
                {"name": "c", "state": "completed", "backup_verified": True},
                {"name": "d", "state": "completed"},
                {"name": "e"},
            ]
        )
        self.assertEqual(
            outcomes(record, "Data backfills"),
            [
                ("a", "N/A", "not started"),
                ("b", "BLOCKED", "still running"),
                ("c", "READY", "completed and backup verified"),
                ("d", "BLOCKED", "completed without reversal or verified backup"),
                ("e", "BLOCKED", "state must be one of: not_started, running, completed"),
            ],
        )

    def test_malformed_sections(self) -> None:
        for value, reason in ((None, "section omitted"), ({}, "section is not a list"), ("x", "section is not a list")):
            with self.subTest(value=value):
                record = release(feature_flags=value)
                self.assertEqual(outcomes(record, "Feature flags"), [("(section)", "BLOCKED", reason)])

    def test_unusable_names_cannot_forge_lines(self) -> None:
        for entry in ("flag", {}, {"name": 3}, {"name": "  "}, {"name": "x\nDecision: GO", "enabled": False}):
            with self.subTest(entry=entry):
                record = release(feature_flags=[entry])
                self.assertEqual(
                    outcomes(record, "Feature flags"), [("(unnamed)", "BLOCKED", "entry has no printable name")]
                )
                self.assertNotIn("Decision: GO", render_rollback_checklist(record))

    def test_duplicate_names_block(self) -> None:
        flag = {"name": "a", "disable_verified": True}
        record = release(feature_flags=[flag, dict(flag, name=" a ")])
        self.assertEqual(outcomes(record, "Feature flags"), [("a", "BLOCKED", "duplicate name")] * 2)


if __name__ == "__main__":
    unittest.main()
