import unittest

from repo_ready.migration_down_path_checker import (
    RULES,
    SEVERITIES,
    MigrationDownPathFinding,
    checkMigrationDownPaths,
)


def step(step_id: str, version: object, down: object = "DROP TABLE t", **extra: object) -> dict:
    return {"id": step_id, "version": version, "down": down, **extra}


def rules(result: dict) -> list[tuple[int, str]]:
    return [(finding.index, finding.rule) for finding in result["findings"]]


class TestHappyPath(unittest.TestCase):
    def test_empty_sequence_is_ok(self) -> None:
        result = checkMigrationDownPaths([])
        self.assertEqual(result["findings"], [])
        self.assertEqual(
            result["summary"],
            {"steps": 0, "reversible": 0, "irreversible": 0, "findings": 0, "error": 0, "warning": 0, "ok": True},
        )

    def test_ordered_reversible_steps_have_no_findings(self) -> None:
        steps = (
            step("create_users", 1),
            step("add_email", "0002", down=["ALTER TABLE users DROP COLUMN email"]),
            step("add_index", 10, down=("DROP INDEX a", "DROP INDEX b")),
        )
        result = checkMigrationDownPaths(steps)
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["summary"]["reversible"], 3)
        self.assertTrue(result["summary"]["ok"])

    def test_explicit_irreversible_flag_false_is_reversible(self) -> None:
        result = checkMigrationDownPaths([step("a", 1, irreversible=False)])
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["summary"]["reversible"], 1)


class TestDownPaths(unittest.TestCase):
    def test_missing_down_key_is_error(self) -> None:
        result = checkMigrationDownPaths([{"id": "a", "version": 1}])
        finding = result["findings"][0]
        self.assertEqual(
            finding,
            MigrationDownPathFinding(0, "a", 1, "missing_down", "error", "step 'a' (version 1) declares no down path"),
        )
        self.assertFalse(result["summary"]["ok"])

    def test_empty_down_values_are_missing(self) -> None:
        steps = [step("a", 1, down=None), step("b", 2, down="   "), step("c", 3, down=[])]
        result = checkMigrationDownPaths(steps)
        self.assertEqual(rules(result), [(0, "missing_down"), (1, "missing_down"), (2, "missing_down")])
        self.assertEqual(result["summary"]["reversible"], 0)

    def test_irreversible_step_is_warning_not_error(self) -> None:
        result = checkMigrationDownPaths([step("a", 1), step("drop_legacy", 2, down=None, irreversible=True)])
        self.assertEqual(rules(result), [(1, "irreversible")])
        self.assertEqual(result["findings"][0].severity, "warning")
        summary = result["summary"]
        self.assertEqual((summary["reversible"], summary["irreversible"]), (1, 1))
        self.assertEqual((summary["error"], summary["warning"]), (0, 1))
        self.assertTrue(summary["ok"])

    def test_irreversible_flag_wins_over_declared_down(self) -> None:
        result = checkMigrationDownPaths([step("a", 1, irreversible=True)])
        self.assertEqual(rules(result), [(0, "irreversible")])
        self.assertEqual(result["summary"]["reversible"], 0)


class TestOrdering(unittest.TestCase):
    def test_lower_version_after_higher_is_unordered(self) -> None:
        result = checkMigrationDownPaths([step("a", 1), step("c", 3), step("b", 2)])
        self.assertEqual(rules(result), [(2, "unordered")])
        self.assertEqual(
            result["findings"][0].message, "step 'b' (version 2) comes after step 1 with higher version 3"
        )

    def test_every_step_below_the_highest_seen_is_unordered(self) -> None:
        result = checkMigrationDownPaths([step("a", 5), step("b", 2), step("c", 3), step("d", 6)])
        self.assertEqual(rules(result), [(1, "unordered"), (2, "unordered")])

    def test_digit_strings_compare_numerically(self) -> None:
        result = checkMigrationDownPaths([step("a", "9"), step("b", "10")])
        self.assertEqual(result["findings"], [])

    def test_duplicate_version_and_id(self) -> None:
        result = checkMigrationDownPaths([step("a", 1), step("b", "0001"), step("a", 2)])
        self.assertEqual(rules(result), [(1, "duplicate_version"), (2, "duplicate_id")])
        self.assertEqual(result["findings"][1].message, "step 'a' (version 2) reuses the id of step 0")


class TestInvalidSteps(unittest.TestCase):
    def test_malformed_steps_are_reported_and_skipped(self) -> None:
        steps = [
            "not a mapping",
            {"version": 1, "down": "x"},
            step(" ", 1),
            step("bool_version", True),
            step("negative", -1),
            step("float", 1.5),
            step("bad_digits", "v1"),
            step("bad_down", 1, down=5),
            step("bad_down_item", 1, down=["ok", ""]),
            step("bad_flag", 1, irreversible="yes"),
        ]
        result = checkMigrationDownPaths(steps)
        self.assertEqual(rules(result), [(index, "invalid_step") for index in range(len(steps))])
        self.assertEqual(result["findings"][0].step_id, None)
        self.assertEqual(result["findings"][3].step_id, "bool_version")
        self.assertTrue(all(finding.version is None for finding in result["findings"]))
        self.assertEqual(result["summary"]["reversible"], 0)

    def test_invalid_steps_do_not_affect_ordering(self) -> None:
        result = checkMigrationDownPaths([step("a", 1), step("bad", 99, down=5), step("b", 2)])
        self.assertEqual(rules(result), [(1, "invalid_step")])

    def test_non_sequence_raises_type_error(self) -> None:
        for value in (None, "steps", {"id": "a"}, iter([])):
            with self.assertRaises(TypeError):
                checkMigrationDownPaths(value)


class TestDeterminism(unittest.TestCase):
    def test_findings_sorted_by_severity_index_and_rule(self) -> None:
        steps = [
            step("a", 2, irreversible=True),
            step("a", 2, down=None),
            step("b", 1, down=None),
        ]
        result = checkMigrationDownPaths(steps)
        self.assertEqual(
            rules(result),
            [
                (1, "duplicate_id"),
                (1, "duplicate_version"),
                (1, "missing_down"),
                (2, "unordered"),
                (2, "missing_down"),
                (0, "irreversible"),
            ],
        )
        self.assertEqual(result["summary"]["error"], 5)
        self.assertEqual(result["summary"]["warning"], 1)
        self.assertEqual(result["summary"]["findings"], 6)

    def test_repeated_runs_are_identical(self) -> None:
        steps = [step("a", 3), step("b", 1, down=None), step("c", 2, irreversible=True)]
        self.assertEqual(checkMigrationDownPaths(steps), checkMigrationDownPaths(list(steps)))

    def test_to_dict_and_constants(self) -> None:
        finding = checkMigrationDownPaths([step("a", 1, down=None)])["findings"][0]
        self.assertEqual(
            finding.to_dict(),
            {
                "index": 0,
                "step_id": "a",
                "version": 1,
                "rule": "missing_down",
                "severity": "error",
                "message": "step 'a' (version 1) declares no down path",
            },
        )
        self.assertEqual(SEVERITIES, ("error", "warning"))
        self.assertIn("unordered", RULES)


if __name__ == "__main__":
    unittest.main()
