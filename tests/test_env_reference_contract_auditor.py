import unittest
from dataclasses import FrozenInstanceError

from repo_ready.env_reference_contract_auditor import (
    DEPRECATED_KEY,
    KINDS,
    MISSING_DEFAULT,
    UNDECLARED_READ,
    UNUSED_DECLARATION,
    EnvVarFinding,
    auditEnvVarContracts,
)


def _summary(findings):
    return [(f.kind, f.variable, f.path, f.line) for f in findings]


class TestHappyPaths(unittest.TestCase):
    def test_clean_inventory_has_no_findings(self) -> None:
        references = [
            {"name": "PORT", "path": "app.py", "line": 3},
            {"name": "LOG_LEVEL", "path": "app.py", "line": 4, "has_default": True},
        ]
        contract = {"PORT": None, "LOG_LEVEL": {"required": False}}
        self.assertEqual(auditEnvVarContracts(references, contract), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(auditEnvVarContracts([], {}), [])
        self.assertEqual(auditEnvVarContracts((), []), [])

    def test_bare_names_and_iterable_contract(self) -> None:
        findings = auditEnvVarContracts(["PORT", "HOST"], ["PORT", "DEBUG"])
        self.assertEqual(
            _summary(findings),
            [(UNDECLARED_READ, "HOST", "", 0), (UNUSED_DECLARATION, "DEBUG", "", 0)],
        )

    def test_generators_are_accepted(self) -> None:
        refs = ({"name": name, "path": "a.py", "line": 1} for name in ("A", "B"))
        contract = (name for name in ("A",))
        self.assertEqual(_summary(auditEnvVarContracts(refs, contract)), [(UNDECLARED_READ, "B", "a.py", 1)])


class TestUndeclaredReads(unittest.TestCase):
    def test_every_read_location_is_reported(self) -> None:
        references = [
            {"name": "SECRET_KEY", "path": "b.py", "line": 9},
            {"name": "SECRET_KEY", "path": "a.py", "line": 2},
            {"name": "SECRET_KEY", "path": "a.py", "line": 1},
        ]
        findings = auditEnvVarContracts(references, {})
        self.assertEqual(
            _summary(findings),
            [
                (UNDECLARED_READ, "SECRET_KEY", "a.py", 1),
                (UNDECLARED_READ, "SECRET_KEY", "a.py", 2),
                (UNDECLARED_READ, "SECRET_KEY", "b.py", 9),
            ],
        )
        self.assertEqual(
            findings[0].message,
            "env variable 'SECRET_KEY' is read at a.py:1 but not declared in the contract",
        )

    def test_duplicate_reads_are_deduplicated(self) -> None:
        ref = {"name": "X", "path": "a.py", "line": 5}
        self.assertEqual(len(auditEnvVarContracts([ref, dict(ref)], {})), 1)

    def test_names_are_case_sensitive(self) -> None:
        findings = auditEnvVarContracts(["port"], ["PORT"])
        self.assertEqual(
            _summary(findings),
            [(UNDECLARED_READ, "port", "", 0), (UNUSED_DECLARATION, "PORT", "", 0)],
        )

    def test_location_message_variants(self) -> None:
        findings = auditEnvVarContracts(["A", {"name": "B", "path": "x.py"}], {})
        self.assertIn("read at an unknown location", findings[0].message)
        self.assertIn("read at x.py but", findings[1].message)

    def test_paths_use_forward_slashes_and_names_are_stripped(self) -> None:
        findings = auditEnvVarContracts([{"name": " A ", "path": "src\\app.py", "line": 1}], {})
        self.assertEqual(_summary(findings), [(UNDECLARED_READ, "A", "src/app.py", 1)])


class TestUnusedDeclarations(unittest.TestCase):
    def test_unread_declarations_are_reported_once(self) -> None:
        findings = auditEnvVarContracts(
            [],
            {"B": None, "A": {"required": False, "default": "x"}, "C": {"deprecated": True}},
        )
        self.assertEqual(
            _summary(findings),
            [
                (UNUSED_DECLARATION, "A", "", 0),
                (UNUSED_DECLARATION, "B", "", 0),
                (UNUSED_DECLARATION, "C", "", 0),
            ],
        )
        self.assertEqual(
            findings[0].message, "env variable 'A' is declared in the contract but never read"
        )


class TestMissingDefaults(unittest.TestCase):
    def test_optional_read_without_any_default(self) -> None:
        references = [
            {"name": "TIMEOUT", "path": "a.py", "line": 7},
            {"name": "TIMEOUT", "path": "b.py", "line": 2, "has_default": True},
        ]
        findings = auditEnvVarContracts(references, {"TIMEOUT": {"required": False}})
        self.assertEqual(_summary(findings), [(MISSING_DEFAULT, "TIMEOUT", "a.py", 7)])
        self.assertEqual(
            findings[0].message,
            "optional env variable 'TIMEOUT' is read at a.py:7 "
            "without a default in the read or the contract",
        )

    def test_contract_default_satisfies_reads(self) -> None:
        references = [{"name": "TIMEOUT", "path": "a.py", "line": 7}]
        for default in ("30", None, 0, ""):
            contract = {"TIMEOUT": {"required": False, "default": default}}
            self.assertEqual(auditEnvVarContracts(references, contract), [])

    def test_required_variables_need_no_default(self) -> None:
        references = [{"name": "DATABASE_URL", "path": "db.py", "line": 1}]
        self.assertEqual(auditEnvVarContracts(references, {"DATABASE_URL": {"required": True}}), [])

    def test_default_value_never_appears_in_findings(self) -> None:
        secret = "hunter2"
        contract = {"TOKEN": {"required": False, "default": secret, "deprecated": True}}
        findings = auditEnvVarContracts([{"name": "TOKEN", "path": "a.py", "line": 1}], contract)
        self.assertEqual(_summary(findings), [(DEPRECATED_KEY, "TOKEN", "a.py", 1)])
        for finding in findings:
            self.assertNotIn(secret, repr(finding))


class TestDeprecatedKeys(unittest.TestCase):
    def test_each_deprecated_read_is_reported_with_replacement(self) -> None:
        references = [
            {"name": "OLD_HOST", "path": "b.py", "line": 1},
            {"name": "OLD_HOST", "path": "a.py", "line": 4},
            {"name": "HOST", "path": "a.py", "line": 5},
        ]
        contract = {"OLD_HOST": {"deprecated": True, "replacement": "HOST"}, "HOST": None}
        findings = auditEnvVarContracts(references, contract)
        self.assertEqual(
            _summary(findings),
            [(DEPRECATED_KEY, "OLD_HOST", "a.py", 4), (DEPRECATED_KEY, "OLD_HOST", "b.py", 1)],
        )
        self.assertEqual(
            findings[0].message,
            "deprecated env variable 'OLD_HOST' is read at a.py:4; use 'HOST' instead",
        )

    def test_deprecated_without_replacement(self) -> None:
        findings = auditEnvVarContracts(["LEGACY"], {"LEGACY": {"deprecated": True}})
        self.assertEqual(findings[0].message, "deprecated env variable 'LEGACY' is read at an unknown location")

    def test_not_deprecated_when_flag_false(self) -> None:
        self.assertEqual(auditEnvVarContracts(["A"], {"A": {"deprecated": False}}), [])

    def test_optional_deprecated_read_reports_both_kinds(self) -> None:
        contract = {"OLD": {"required": False, "deprecated": True}}
        findings = auditEnvVarContracts([{"name": "OLD", "path": "a.py", "line": 2}], contract)
        self.assertEqual(
            _summary(findings),
            [(MISSING_DEFAULT, "OLD", "a.py", 2), (DEPRECATED_KEY, "OLD", "a.py", 2)],
        )


class TestDeterminism(unittest.TestCase):
    def test_order_is_independent_of_input_order(self) -> None:
        references = [
            {"name": "Z", "path": "a.py", "line": 1},
            {"name": "OLD", "path": "a.py", "line": 2},
            {"name": "OPT", "path": "a.py", "line": 3},
            {"name": "B", "path": "a.py", "line": 4},
        ]
        contract = {
            "UNUSED": None,
            "OLD": {"deprecated": True},
            "OPT": {"required": False},
        }
        expected = [
            (UNDECLARED_READ, "B", "a.py", 4),
            (UNDECLARED_READ, "Z", "a.py", 1),
            (UNUSED_DECLARATION, "UNUSED", "", 0),
            (MISSING_DEFAULT, "OPT", "a.py", 3),
            (DEPRECATED_KEY, "OLD", "a.py", 2),
        ]
        forward = auditEnvVarContracts(references, contract)
        backward = auditEnvVarContracts(
            list(reversed(references)), dict(reversed(list(contract.items())))
        )
        self.assertEqual(_summary(forward), expected)
        self.assertEqual(forward, backward)
        self.assertEqual([f.kind for f in forward], sorted((f.kind for f in forward), key=KINDS.index))

    def test_inputs_are_not_mutated(self) -> None:
        references = [{"name": "A", "path": "a.py", "line": 1}]
        contract = {"A": {"required": False}}
        auditEnvVarContracts(references, contract)
        self.assertEqual(references, [{"name": "A", "path": "a.py", "line": 1}])
        self.assertEqual(contract, {"A": {"required": False}})


class TestFinding(unittest.TestCase):
    def test_finding_is_frozen_and_serialisable(self) -> None:
        finding = auditEnvVarContracts(["A"], {})[0]
        self.assertIsInstance(finding, EnvVarFinding)
        with self.assertRaises(FrozenInstanceError):
            finding.kind = "other"  # type: ignore[misc]
        self.assertEqual(
            finding.to_dict(),
            {
                "kind": UNDECLARED_READ,
                "variable": "A",
                "path": "",
                "line": 0,
                "message": "env variable 'A' is read at an unknown location but not declared in the contract",
            },
        )


class TestValidation(unittest.TestCase):
    def test_bad_references_argument(self) -> None:
        for bad in ("PORT", b"PORT", {"name": "PORT"}, 3, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                auditEnvVarContracts(bad, {})

    def test_bad_reference_items(self) -> None:
        type_errors = [
            3,
            {"name": 3},
            {"name": "A", "path": 1},
            {"name": "A", "line": "1"},
            {"name": "A", "line": True},
            {"name": "A", "has_default": "yes"},
        ]
        for bad in type_errors:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                auditEnvVarContracts([bad], {})
        value_errors = [
            "",
            "  ",
            "A B",
            "A=1",
            {"path": "a.py"},
            {"name": "A", "line": -1},
            {"name": "A", "unexpected": 1},
        ]
        for bad in value_errors:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                auditEnvVarContracts([bad], {})

    def test_bad_contracts(self) -> None:
        for bad in ("PORT", b"PORT", 3, None, [3], {3: None}, {"A": "text"}, {"A": {"required": "no"}},
                    {"A": {"deprecated": 1}}, {"A": {"replacement": 5}}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                auditEnvVarContracts([], bad)
        for bad in ([""], {"": None}, {"A": {"unknown": True}}, {"A": None, " A": None},
                    {"A": {"replacement": "B C"}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                auditEnvVarContracts([], bad)


if __name__ == "__main__":
    unittest.main()
