import unittest

from repo_ready.api_contract_surface_diff import (
    ADDITIVE,
    BREAKING,
    COMPATIBLE,
    ContractSurfaceDiff,
    SurfaceChange,
    diff_api_contract_surface,
)


def req(name: str) -> dict:
    return {"name": name, "required": True}


def opt(name: str) -> dict:
    return {"name": name, "required": False}


BASE = {
    "pkg.client": {
        "connect": [req("host"), opt("timeout")],
        "close": [],
    },
    "pkg.util": {"slugify": [req("text")]},
}


def kinds(diff: ContractSurfaceDiff) -> list[tuple[str, str, str, str, str]]:
    return [
        (c.kind, c.severity, c.module, c.symbol, c.parameter) for c in diff.changes
    ]


def with_connect(params: list[dict]) -> dict:
    return {**BASE, "pkg.client": {**BASE["pkg.client"], "connect": params}}


class TestNoChanges(unittest.TestCase):
    def test_identical_surfaces_have_no_changes(self) -> None:
        diff = diff_api_contract_surface(BASE, BASE)
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking)
        self.assertEqual(diff.counts(), {BREAKING: 0, ADDITIVE: 0, COMPATIBLE: 0})

    def test_empty_surfaces(self) -> None:
        self.assertEqual(diff_api_contract_surface({}, {}).changes, ())

    def test_required_defaults_to_false(self) -> None:
        old = {"m": {"f": [{"name": "x"}]}}
        new = {"m": {"f": [opt("x")]}}
        self.assertEqual(diff_api_contract_surface(old, new).changes, ())


class TestModulesAndSymbols(unittest.TestCase):
    def test_module_added_and_removed(self) -> None:
        new = {"pkg.client": BASE["pkg.client"], "pkg.extra": {}}
        diff = diff_api_contract_surface(BASE, new)
        self.assertEqual(
            kinds(diff),
            [
                ("module_added", ADDITIVE, "pkg.extra", "", ""),
                ("module_removed", BREAKING, "pkg.util", "", ""),
            ],
        )
        self.assertTrue(diff.has_breaking)

    def test_removed_module_reports_only_module_level_change(self) -> None:
        diff = diff_api_contract_surface(BASE, {"pkg.client": BASE["pkg.client"]})
        self.assertEqual(len(diff.changes), 1)
        self.assertEqual(diff.changes[0].kind, "module_removed")

    def test_symbol_added_and_removed(self) -> None:
        new = {**BASE, "pkg.util": {"humanize": []}}
        diff = diff_api_contract_surface(BASE, new)
        self.assertEqual(
            kinds(diff),
            [
                ("symbol_added", ADDITIVE, "pkg.util", "humanize", ""),
                ("symbol_removed", BREAKING, "pkg.util", "slugify", ""),
            ],
        )


class TestParameters(unittest.TestCase):
    def test_optional_parameter_added_is_additive(self) -> None:
        diff = diff_api_contract_surface(
            BASE, with_connect([req("host"), opt("timeout"), opt("retries")])
        )
        self.assertEqual(
            kinds(diff),
            [("parameter_added", ADDITIVE, "pkg.client", "connect", "retries")],
        )
        self.assertFalse(diff.has_breaking)

    def test_required_parameter_added_is_breaking(self) -> None:
        diff = diff_api_contract_surface(
            BASE, with_connect([req("host"), opt("timeout"), req("port")])
        )
        self.assertEqual(
            kinds(diff),
            [("parameter_added", BREAKING, "pkg.client", "connect", "port")],
        )

    def test_parameter_removed_is_breaking(self) -> None:
        diff = diff_api_contract_surface(BASE, with_connect([req("host")]))
        self.assertEqual(
            kinds(diff),
            [("parameter_removed", BREAKING, "pkg.client", "connect", "timeout")],
        )

    def test_optional_to_required_is_breaking(self) -> None:
        diff = diff_api_contract_surface(BASE, with_connect([req("host"), req("timeout")]))
        self.assertEqual(
            kinds(diff),
            [("parameter_now_required", BREAKING, "pkg.client", "connect", "timeout")],
        )

    def test_required_to_optional_is_compatible(self) -> None:
        diff = diff_api_contract_surface(BASE, with_connect([opt("host"), opt("timeout")]))
        self.assertEqual(
            kinds(diff),
            [("parameter_now_optional", COMPATIBLE, "pkg.client", "connect", "host")],
        )
        self.assertFalse(diff.has_breaking)
        self.assertEqual(len(diff.compatible), 1)

    def test_reordered_parameters_are_breaking(self) -> None:
        diff = diff_api_contract_surface(BASE, with_connect([opt("timeout"), req("host")]))
        self.assertEqual(
            kinds(diff),
            [("parameters_reordered", BREAKING, "pkg.client", "connect", "")],
        )
        self.assertIn("(host, timeout)", diff.changes[0].migration_note)
        self.assertIn("(timeout, host)", diff.changes[0].migration_note)

    def test_removal_alone_does_not_count_as_reorder(self) -> None:
        old = {"m": {"f": [req("a"), opt("b"), opt("c")]}}
        new = {"m": {"f": [req("a"), opt("c")]}}
        diff = diff_api_contract_surface(old, new)
        self.assertEqual([c.kind for c in diff.changes], ["parameter_removed"])


class TestDeterminism(unittest.TestCase):
    OLD = {
        "b.mod": {"g": [req("x")], "f": [opt("y")]},
        "a.mod": {"h": [req("p"), req("q")]},
        "gone": {"z": []},
    }
    NEW = {
        "a.mod": {"h": [opt("p"), req("q"), req("r")], "new_fn": []},
        "b.mod": {"f": [], "g": [req("x"), opt("w")]},
        "fresh": {},
    }

    def test_changes_are_sorted(self) -> None:
        diff = diff_api_contract_surface(self.OLD, self.NEW)
        self.assertEqual(
            kinds(diff),
            [
                ("parameter_now_optional", COMPATIBLE, "a.mod", "h", "p"),
                ("parameter_added", BREAKING, "a.mod", "h", "r"),
                ("symbol_added", ADDITIVE, "a.mod", "new_fn", ""),
                ("parameter_removed", BREAKING, "b.mod", "f", "y"),
                ("parameter_added", ADDITIVE, "b.mod", "g", "w"),
                ("module_added", ADDITIVE, "fresh", "", ""),
                ("module_removed", BREAKING, "gone", "", ""),
            ],
        )
        self.assertEqual(diff.counts(), {BREAKING: 3, ADDITIVE: 3, COMPATIBLE: 1})

    def test_input_order_does_not_change_output(self) -> None:
        reversed_old = dict(reversed(list(self.OLD.items())))
        reversed_new = dict(reversed(list(self.NEW.items())))
        self.assertEqual(
            diff_api_contract_surface(self.OLD, self.NEW),
            diff_api_contract_surface(reversed_old, reversed_new),
        )

    def test_repeated_runs_are_identical(self) -> None:
        first = diff_api_contract_surface(self.OLD, self.NEW).to_dict()
        second = diff_api_contract_surface(self.OLD, self.NEW).to_dict()
        self.assertEqual(first, second)


class TestMigrationNotes(unittest.TestCase):
    def test_every_change_has_a_note_naming_its_target(self) -> None:
        diff = diff_api_contract_surface(TestDeterminism.OLD, TestDeterminism.NEW)
        for change in diff.changes:
            self.assertTrue(change.migration_note)
            self.assertIn(change.module, change.migration_note)
            if change.parameter:
                self.assertIn(change.parameter, change.migration_note)

    def test_exact_notes(self) -> None:
        diff = diff_api_contract_surface(BASE, with_connect([req("host"), req("timeout")]))
        self.assertEqual(
            diff.changes[0].migration_note,
            "Parameter 'timeout' of pkg.client.connect is now required; "
            "pass 'timeout' explicitly wherever it was omitted.",
        )
        diff = diff_api_contract_surface(BASE, {"pkg.client": BASE["pkg.client"]})
        self.assertEqual(
            diff.changes[0].migration_note,
            "Module 'pkg.util' was removed; replace every import of 'pkg.util'.",
        )


class TestSerialization(unittest.TestCase):
    def test_to_dict(self) -> None:
        diff = diff_api_contract_surface(BASE, with_connect([req("host")]))
        self.assertEqual(
            diff.to_dict(),
            {
                "counts": {BREAKING: 1, ADDITIVE: 0, COMPATIBLE: 0},
                "changes": [
                    {
                        "kind": "parameter_removed",
                        "severity": BREAKING,
                        "module": "pkg.client",
                        "symbol": "connect",
                        "parameter": "timeout",
                        "migration_note": "Parameter 'timeout' was removed from "
                        "pkg.client.connect; stop passing 'timeout' at every call site.",
                    }
                ],
            },
        )
        self.assertIsInstance(diff.changes[0], SurfaceChange)

    def test_by_severity_rejects_unknown(self) -> None:
        diff = diff_api_contract_surface({}, {})
        with self.assertRaises(ValueError):
            diff.by_severity("minor")


class TestValidation(unittest.TestCase):
    def test_surface_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_api_contract_surface([], {})

    def test_module_must_map_symbols(self) -> None:
        with self.assertRaises(TypeError):
            diff_api_contract_surface({"m": ["f"]}, {})

    def test_empty_module_name(self) -> None:
        with self.assertRaises(ValueError):
            diff_api_contract_surface({}, {"": {}})

    def test_empty_symbol_name(self) -> None:
        with self.assertRaises(ValueError):
            diff_api_contract_surface({"m": {"": []}}, {})

    def test_parameters_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            diff_api_contract_surface({"m": {"f": "x"}}, {})

    def test_parameter_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_api_contract_surface({"m": {"f": ["x"]}}, {})

    def test_parameter_name_required(self) -> None:
        with self.assertRaises(ValueError):
            diff_api_contract_surface({"m": {"f": [{"required": True}]}}, {})

    def test_duplicate_parameter(self) -> None:
        with self.assertRaises(ValueError):
            diff_api_contract_surface({}, {"m": {"f": [req("x"), opt("x")]}})

    def test_required_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            diff_api_contract_surface({"m": {"f": [{"name": "x", "required": "yes"}]}}, {})


if __name__ == "__main__":
    unittest.main()
