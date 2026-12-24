"""Tests for the layered config resolver and its policy linter."""

from __future__ import annotations

import unittest

from repo_ready.config_linter_l23_a04 import lint_config, lint_matrix
from repo_ready.config_resolver_l23_a04 import (
    ConfigCycleError,
    ConfigError,
    InterpolationError,
    SchemaValidationError,
    resolve_config,
)

LAYERS = {
    "base": {"values": {"db": {"host": "localhost", "port": 5432}, "tags": ["a"], "debug": False}},
    "staging": {"extends": "base", "values": {"db": {"host": "stage.db"}}},
    "prod": {"extends": "base", "values": {"db": {"host": "prod.db"}, "tags": ["b"]}},
}


def layered(base: dict, prod: dict) -> dict:
    return {"base": {"values": base}, "prod": {"extends": "base", "values": prod}}


def rules(findings, rule: str) -> list[tuple[str, str]]:
    return [(f.path, f.layer) for f in findings if f.rule == rule]


class TestInheritance(unittest.TestCase):
    def test_deep_merge_and_provenance(self) -> None:
        result = resolve_config(LAYERS, "prod", overrides={"db": {"port": 6000}})
        self.assertEqual(
            result.values,
            {"db": {"host": "prod.db", "port": 6000}, "tags": ["b"], "debug": False},
        )
        self.assertEqual(
            result.provenance,
            {"db.host": "prod", "db.port": "override", "debug": "base", "tags": "prod"},
        )
        self.assertEqual([layer.name for layer in result.layers], ["base", "prod", "override"])
        self.assertEqual(LAYERS["base"]["values"]["db"]["port"], 5432)

    def test_diamond_applies_each_layer_once_in_order(self) -> None:
        layers = {
            "base": {"values": {"x": 1, "y": 1}},
            "a": {"extends": "base", "values": {"x": 2}},
            "b": {"extends": "base", "values": {"y": 3}},
            "leaf": {"extends": ["a", "b"]},
        }
        result = resolve_config(layers, "leaf")
        self.assertEqual(result.values, {"x": 2, "y": 3})
        self.assertEqual([layer.name for layer in result.layers], ["base", "a", "b", "leaf"])

    def test_type_changes_replace_subtrees(self) -> None:
        result = resolve_config(layered({"a": {"b": 1}, "c": 2}, {"a": 5, "c": {"d": 3}}), "prod")
        self.assertEqual(result.values, {"a": 5, "c": {"d": 3}})
        self.assertEqual(result.provenance, {"a": "prod", "c.d": "prod"})

    def test_cycles_are_detected(self) -> None:
        layers = {"a": {"extends": "b"}, "b": {"extends": "c"}, "c": {"extends": "a"}}
        with self.assertRaises(ConfigCycleError) as caught:
            resolve_config(layers, "a")
        self.assertEqual(caught.exception.cycle, ("a", "b", "c", "a"))
        with self.assertRaises(ConfigCycleError):
            resolve_config({"a": {"extends": "a"}}, "a")
        with self.assertRaises(ConfigCycleError):
            lint_matrix(layers)

    def test_invalid_input_is_rejected(self) -> None:
        for layers in (
            {"prod": {"extends": "missing"}},
            {"prod": {"values": {"a.b": 1}}},
            {"prod": {"value": {}}},
        ):
            with self.subTest(layers=layers), self.assertRaises(ConfigError):
                resolve_config(layers, "prod")


class TestInterpolation(unittest.TestCase):
    def test_variables_config_references_and_escapes(self) -> None:
        values = {
            "host": "${HOST}",
            "port": 80,
            "url": "http://${host}:${port}",
            "copy": "${port}",
            "literal": "$${HOST}",
            "list": ["${HOST}"],
        }
        result = resolve_config({"e": {"values": values}}, "e", variables={"HOST": "h"})
        self.assertEqual(result.values["url"], "http://h:80")
        self.assertEqual(result.values["copy"], 80)
        self.assertEqual(result.values["literal"], "${HOST}")
        self.assertEqual(result.values["list"], ["h"])

    def test_unresolved_variable_fails_closed(self) -> None:
        with self.assertRaises(InterpolationError) as caught:
            resolve_config(layered({}, {"db": {"host": "${NOPE}"}}), "prod")
        self.assertEqual((caught.exception.path, caught.exception.layer), ("db.host", "prod"))
        with self.assertRaises(InterpolationError):
            lint_config(layered({}, {"a": "${NOPE}"}), "prod")

    def test_bad_references_fail(self) -> None:
        for values in (
            {"a": "${b}", "b": "${a}"},
            {"a": "${"},
            {"a": "${}"},
            {"a": "${m}", "m": {"k": 1}},
            {"a": "x${n}", "n": None},
        ):
            with self.subTest(values=values), self.assertRaises(InterpolationError):
                resolve_config({"e": {"values": values}}, "e")

    def test_exponential_expansion_is_bounded(self) -> None:
        values = {"v0": "x" * 100}
        for index in range(1, 30):
            values[f"v{index}"] = f"${{v{index - 1}}}${{v{index - 1}}}"
        with self.assertRaises(InterpolationError):
            resolve_config({"e": {"values": values}}, "e")


class TestSchema(unittest.TestCase):
    SCHEMA = {
        "name": {"type": "str", "required": True},
        "workers": {"type": "int", "min": 1},
        "ratio": {"type": "float"},
        "on": {"type": "bool"},
        "mode": {"type": "enum", "choices": ["a", "b"]},
        "load": {"type": "range", "min": 0, "max": 1},
    }

    def resolve(self, values: dict, **options: object):
        return resolve_config({"e": {"values": values}}, "e", schema=self.SCHEMA, **options)

    def test_valid_values_and_variable_parsing(self) -> None:
        values = {"name": "n", "workers": "${W}", "ratio": 1, "on": "${ON}", "mode": "a", "load": "${L}"}
        result = self.resolve(values, variables={"W": "4", "ON": "false", "L": "0.5"})
        self.assertEqual(result.values["workers"], 4)
        self.assertIs(result.values["on"], False)
        self.assertEqual(result.values["load"], 0.5)

    def test_violations_are_sorted_and_omit_values(self) -> None:
        values = {"workers": True, "ratio": "s3cr3t", "on": 1, "mode": "c", "load": 2}
        with self.assertRaises(SchemaValidationError) as caught:
            self.resolve(values)
        self.assertEqual(
            [(v.path, v.code) for v in caught.exception.violations],
            [
                ("load", "range"),
                ("mode", "choice"),
                ("name", "missing"),
                ("on", "type"),
                ("ratio", "type"),
                ("workers", "type"),
            ],
        )
        self.assertNotIn("s3cr3t", str(caught.exception))

    def test_malformed_schema_is_rejected(self) -> None:
        for spec in ({"type": "date"}, {"type": "enum"}, {"type": "range"}, {"type": "int", "mn": 1}):
            with self.subTest(spec=spec), self.assertRaises(ConfigError):
                resolve_config({"e": {}}, "e", schema={"a": spec})


class TestSecretRule(unittest.TestCase):
    def test_secret_keys_and_values_in_any_layer(self) -> None:
        layers = layered(
            {"db": {"password": "hunter2"}, "note": "AKIA" + "A" * 16},
            {
                "db": {"password": "${PW}"},
                "apiKey": "abc123",
                "url": "postgres://u:pa55@h/db",
                "secrets": {"salt": "xyz"},
                "items": [{"token": "t0k"}],
            },
        )
        findings = lint_config(layers, "prod", variables={"PW": "p"})
        self.assertEqual(
            rules(findings, "secret-plaintext"),
            [
                ("apiKey", "prod"),
                ("db.password", "base"),
                ("items[0].token", "prod"),
                ("note", "base"),
                ("secrets.salt", "prod"),
                ("url", "prod"),
            ],
        )
        self.assertNotIn("hunter2", repr(findings))

    def test_indirect_literal_is_flagged(self) -> None:
        findings = lint_config(layered({"x": "hunter2"}, {"password": "${x}"}), "prod")
        self.assertEqual(rules(findings, "secret-plaintext"), [("x", "base")])

    def test_references_and_non_secrets_pass(self) -> None:
        values = {
            "password": "${PW}",
            "connection_string": "postgres://u:${PW}@h/db",
            "token_ttl": 60,
            "secret_rotation_enabled": True,
        }
        self.assertEqual(lint_config({"prod": {"values": values}}, "prod", variables={"PW": "p"}), [])


class TestDebugRule(unittest.TestCase):
    LAYERS = {
        "base": {"values": {"debug": True, "log_level": "DEBUG", "api": {"debug": {"enabled": "yes"}}}},
        "prod": {"extends": "base"},
        "prod-eu": {"extends": "prod"},
        "dev": {"extends": "base"},
    }

    def test_production_and_its_descendants(self) -> None:
        for environment in ("prod", "prod-eu"):
            findings = lint_config(self.LAYERS, environment)
            self.assertEqual(
                rules(findings, "production-debug"),
                [("api.debug.enabled", "base"), ("debug", "base"), ("log_level", "base")],
            )

    def test_non_production_and_disabled_flags_pass(self) -> None:
        self.assertEqual(lint_config(self.LAYERS, "dev"), [])
        findings = lint_config(self.LAYERS, "prod", overrides={"debug": False})
        self.assertNotIn("debug", [f.path for f in findings])


class TestMissingAndUnusedRules(unittest.TestCase):
    def test_missing_required_and_schema_violation(self) -> None:
        schema = {"db.host": {"type": "str", "required": True}, "n": {"type": "int"}}
        findings = lint_config({"prod": {"values": {"n": "x"}}}, "prod", schema=schema)
        self.assertEqual(rules(findings, "missing-required-key"), [("db.host", "prod")])
        self.assertEqual(rules(findings, "schema-violation"), [("n", "prod")])
        self.assertEqual({f.severity for f in findings}, {"error"})

    def test_unused_override_keys(self) -> None:
        layers = layered(
            {"db": {"host": "h", "port": 1}, "m": {}},
            {
                "db": {"host": "h", "prot": 2},
                "m": {"new": 1},
                "declared": 1,
                "name": "n",
                "greeting": "${name}",
            },
        )
        findings = lint_config(layers, "prod", schema={"declared": {"type": "int"}})
        self.assertEqual(
            rules(findings, "unused-override-key"),
            [("db.host", "prod"), ("db.prot", "prod"), ("greeting", "prod")],
        )
        self.assertEqual({f.severity for f in findings}, {"warning"})


class TestMatrix(unittest.TestCase):
    def test_matrix_is_sorted_and_deterministic(self) -> None:
        layers = {
            "base": {"values": {"password": "p"}},
            "b": {"extends": "base"},
            "a": {"extends": "base", "values": {"typo": 1}},
        }
        findings = lint_matrix(layers)
        self.assertEqual(
            [(f.environment, f.path, f.rule) for f in findings],
            [
                ("a", "password", "secret-plaintext"),
                ("a", "typo", "unused-override-key"),
                ("b", "password", "secret-plaintext"),
            ],
        )
        self.assertEqual(findings, lint_matrix(dict(reversed(layers.items())), ["b", "a"]))
        self.assertEqual(findings[0].to_dict()["layer"], "base")


if __name__ == "__main__":
    unittest.main()
