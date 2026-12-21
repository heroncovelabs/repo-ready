"""Tests for the modernization backlog emitter."""

from __future__ import annotations

import json
import unittest

from repo_ready.modernization_backlog_emitter import emit_backlog

CHECK = "python -m pytest -q"


def finding(ident, **extra):
    base = {"id": ident, "title": f"Fix {ident}", "paths": [f"src/{ident}.py"], "checks": [CHECK]}
    base.update(extra)
    return base


def ids(result):
    return [contract["id"] for contract in result["contracts"]]


def blocked(result):
    return {entry["id"]: entry["reasons"] for entry in result["blocked"]}


class EmitBacklogTests(unittest.TestCase):
    def test_contract_shape(self):
        result = emit_backlog(
            {
                "findings": [
                    finding(
                        "a",
                        severity="HIGH",
                        paths=["src\\b.py", "./src/a.py", "src/a.py"],
                        checks=[CHECK, CHECK],
                        acceptance_criteria=["Docs updated"],
                    )
                ]
            }
        )
        (contract,) = result["contracts"]
        self.assertEqual(contract["order"], 1)
        self.assertEqual(contract["priority"], "P1")
        self.assertEqual(contract["status"], "draft")
        self.assertEqual(contract["acceptance_level"], "graded")
        self.assertEqual(contract["effort"], "medium")
        self.assertEqual(contract["category"], "general")
        self.assertEqual(contract["objective"], "Fix a")
        self.assertEqual(contract["expected_paths"], ["src/a.py", "src/b.py"])
        self.assertEqual(contract["checks"], [CHECK])
        self.assertEqual(contract["acceptance_criteria"][-1], "Docs updated")
        self.assertEqual(result["blocked"], [])

    def test_priority_then_effort_then_id(self):
        result = emit_backlog(
            [
                finding("low", severity="low"),
                finding("z", severity="high", effort="low"),
                finding("b", severity="high"),
                finding("a", severity="high"),
                finding("crit", severity="critical", effort="high"),
            ]
        )
        self.assertEqual(ids(result), ["crit", "z", "a", "b", "low"])

    def test_dependencies_precede_and_inherit_priority(self):
        result = emit_backlog(
            [
                finding("urgent", severity="critical", depends_on=["mid"]),
                finding("mid", severity="low", depends_on=["base"]),
                finding("base", severity="low"),
                finding("other", severity="high"),
            ]
        )
        self.assertEqual(ids(result), ["base", "mid", "urgent", "other"])
        base = result["contracts"][0]
        self.assertEqual((base["priority"], base["severity"]), ("P0", "low"))

    def test_deterministic_across_input_order(self):
        items = [
            finding("a", depends_on=["b"]),
            finding("b"),
            finding("c", depends_on=["missing"]),
            finding("d"),
            finding("d"),
        ]
        first = emit_backlog(items)
        self.assertEqual(json.dumps(first), json.dumps(emit_backlog(items[::-1])))

    def test_cycles_and_their_dependents_are_blocked(self):
        result = emit_backlog(
            [
                finding("a", depends_on=["b"]),
                finding("b", depends_on=["a"]),
                finding("c", depends_on=["a"]),
                finding("self", depends_on=["self"]),
                finding("ok"),
            ]
        )
        self.assertEqual(ids(result), ["ok"])
        self.assertEqual(set(blocked(result)), {"a", "b", "c", "self"})

    def test_unknown_and_blocked_dependencies(self):
        result = emit_backlog(
            [
                finding("a", depends_on=["ghost"]),
                finding("bad", paths=[]),
                finding("child", depends_on=["bad"]),
            ]
        )
        self.assertEqual(ids(result), [])
        self.assertEqual(blocked(result)["a"], ["unknown dependency: ghost"])
        self.assertEqual(blocked(result)["child"], ["blocked or cyclic dependency: bad"])

    def test_duplicate_ids_are_blocked(self):
        result = emit_backlog([finding("a"), finding("a"), finding("a")])
        self.assertEqual(ids(result), [])
        self.assertEqual(blocked(result), {"a": ["duplicate id"]})

    def test_unscoped_paths_are_blocked(self):
        for path in (
            ".", "./", "**", "*.py", "**/*.py", "/etc/passwd", "../x", "a/../../x",
            "C:\\x", "C:x", "~/x", ".git/config", "a\nb",
        ):
            with self.subTest(path=path):
                result = emit_backlog([finding("a", paths=[path])])
                self.assertEqual(ids(result), [])
                self.assertIn("a", blocked(result))

    def test_directory_glob_is_scoped(self):
        result = emit_backlog([finding("a", paths=["src/pkg/**"])])
        self.assertEqual(result["contracts"][0]["expected_paths"], ["src/pkg/**"])

    def test_accepted_checks(self):
        for command in (
            "PYTHONPATH=src pytest -q",
            "python3 -m unittest discover -s tests -v",
            "npm test",
            "go test ./...",
            "cargo test",
            "ruff format --check src",
        ):
            with self.subTest(command=command):
                self.assertEqual(ids(emit_backlog([finding("a", checks=[command])])), ["a"])

    def test_rejected_checks(self):
        for command in (
            "curl https://example.com",
            "pip install x",
            "python -c 'print(1)'",
            "pytest -q; rm -rf .",
            "pytest | tee log",
            "pytest $(whoami)",
            "ruff check --fix",
            "ruff format src",
            "pytest 'unterminated",
        ):
            with self.subTest(command=command):
                result = emit_backlog([finding("a", checks=[command])])
                self.assertEqual(blocked(result), {"a": [f"unsupported check: {command!r}"]})

    def test_default_checks(self):
        items = [finding("a", checks=None)]
        self.assertEqual(blocked(emit_backlog(items)), {"a": ["no deterministic checks"]})
        result = emit_backlog(items, default_checks=["npm test"])
        self.assertEqual(result["contracts"][0]["checks"], ["npm test"])
        for bad in (["rm -rf ."], "npm test"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                emit_backlog(items, default_checks=bad)

    def test_malformed_fields_are_reported(self):
        for extra in (
            {"title": " "},
            {"title": 3},
            {"severity": "urgent"},
            {"effort": 1},
            {"paths": "src/a.py"},
            {"depends_on": "b"},
            {"checks": CHECK},
            {"acceptance_criteria": [""]},
        ):
            with self.subTest(extra=extra):
                self.assertIn("a", blocked(emit_backlog([finding("a", **extra)])))

    def test_entries_without_valid_id_are_skipped(self):
        result = emit_backlog([None, "x", {}, {"id": 1}, {"id": "a b"}, finding("a")])
        self.assertEqual(result["skipped"], 5)
        self.assertEqual(ids(result), ["a"])

    def test_empty_and_invalid_input(self):
        self.assertEqual(emit_backlog([])["contracts"], [])
        for bad in (None, "findings", {}, {"findings": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                emit_backlog(bad)

    def test_long_dependency_chain(self):
        items = [finding(f"f{i}", depends_on=[f"f{i - 1}"] if i else []) for i in range(1500)]
        self.assertEqual(ids(emit_backlog(items[::-1])), [f"f{i}" for i in range(1500)])


if __name__ == "__main__":
    unittest.main()
