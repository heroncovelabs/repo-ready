import unittest

from repo_ready.config_linter_l23_a04 import FAIL, WARN, lint_config
from repo_ready.config_resolver_l23_a04 import (
    ConfigCycleError,
    Field,
    InterpolationError,
    SchemaError,
    UnknownLayerError,
    interpolate,
    resolve_layers,
    validate_schema,
)

LAYERS = {
    "base": {"db": {"host": "localhost", "port": 5432}, "debug": False},
    "staging": {"extends": ["base"], "db": {"host": "stg.internal"}},
    "production": {"extends": ["base"], "db": {"port": 6432}, "debug": True},
}


class TestResolve(unittest.TestCase):
    def test_base_and_environment_deep_merge(self) -> None:
        result = resolve_layers(LAYERS, "staging")
        self.assertEqual(
            result.values,
            {"db.host": "stg.internal", "db.port": 5432, "debug": False},
        )

    def test_provenance_records_setting_layer(self) -> None:
        result = resolve_layers(LAYERS, "production")
        self.assertEqual(
            result.provenance,
            {"db.host": "base", "db.port": "production", "debug": "production"},
        )

    def test_override_layer_wins_over_environment(self) -> None:
        layers = dict(LAYERS, local={"extends": ["staging"], "debug": True})
        result = resolve_layers(layers, "local")
        self.assertEqual(result.values["debug"], True)
        self.assertEqual(result.provenance["debug"], "local")
        self.assertEqual(result.provenance["db.host"], "staging")

    def test_base_resolves_alone(self) -> None:
        result = resolve_layers(LAYERS, "base")
        self.assertEqual(result.provenance["db.port"], "base")

    def test_cycle_detected(self) -> None:
        layers = {
            "base": {},
            "a": {"extends": ["b"]},
            "b": {"extends": ["a"]},
        }
        with self.assertRaisesRegex(ConfigCycleError, "a -> b -> a"):
            resolve_layers(layers, "a")

    def test_self_cycle_detected(self) -> None:
        with self.assertRaises(ConfigCycleError):
            resolve_layers({"base": {}, "a": {"extends": ["a"]}}, "a")

    def test_unknown_layer_and_empty_name(self) -> None:
        with self.assertRaises(UnknownLayerError):
            resolve_layers(LAYERS, "missing")
        with self.assertRaises(UnknownLayerError):
            resolve_layers(LAYERS, "")
        with self.assertRaises(UnknownLayerError):
            resolve_layers({"base": {}, "a": {"extends": ["nope"]}}, "a")


class TestSchema(unittest.TestCase):
    SCHEMA = {
        "db.host": Field("str", required=True),
        "db.port": Field("range", minimum=1, maximum=65535),
        "debug": Field("bool"),
        "tier": Field("enum", choices=("low", "high")),
    }

    def test_valid_values_pass(self) -> None:
        validate_schema(
            {"db.host": "h", "db.port": 5432, "debug": False, "tier": "low"}, self.SCHEMA
        )

    def test_missing_required(self) -> None:
        with self.assertRaisesRegex(SchemaError, "missing required key: db.host"):
            validate_schema({"db.port": 1}, self.SCHEMA)

    def test_range_boundaries(self) -> None:
        validate_schema({"db.host": "h", "db.port": 65535}, self.SCHEMA)
        with self.assertRaisesRegex(SchemaError, "db.port must be <= 65535"):
            validate_schema({"db.host": "h", "db.port": 65536}, self.SCHEMA)
        with self.assertRaisesRegex(SchemaError, "db.port must be >= 1"):
            validate_schema({"db.host": "h", "db.port": 0}, self.SCHEMA)

    def test_type_and_enum_errors(self) -> None:
        with self.assertRaisesRegex(SchemaError, "debug must be bool"):
            validate_schema({"db.host": "h", "debug": "yes"}, self.SCHEMA)
        with self.assertRaisesRegex(SchemaError, "tier must be one of"):
            validate_schema({"db.host": "h", "tier": "mid"}, self.SCHEMA)
        with self.assertRaisesRegex(SchemaError, "db.port must be a number"):
            validate_schema({"db.host": "h", "db.port": True}, self.SCHEMA)

    def test_unknown_key_rejected(self) -> None:
        with self.assertRaisesRegex(SchemaError, "unknown key: extra"):
            validate_schema({"db.host": "h", "extra": 1}, self.SCHEMA)

    def test_invalid_field_definitions(self) -> None:
        with self.assertRaises(SchemaError):
            Field("color")
        with self.assertRaises(SchemaError):
            Field("enum")
        with self.assertRaises(SchemaError):
            Field("range", minimum=5, maximum=1)


class TestInterpolation(unittest.TestCase):
    def test_substitutes_variables(self) -> None:
        out = interpolate({"url": "http://${HOST}:${PORT}", "n": 3}, {"HOST": "h", "PORT": "1"})
        self.assertEqual(out, {"n": 3, "url": "http://h:1"})

    def test_unresolved_variable_fails_closed(self) -> None:
        with self.assertRaisesRegex(InterpolationError, r"\$\{MISSING\} in url"):
            interpolate({"url": "${MISSING}"}, {})


class TestLint(unittest.TestCase):
    def test_secret_plaintext_flagged(self) -> None:
        layers = {"base": {"api": {"token": "abc123"}, "x": {"token": "${TOKEN}"}}}
        findings = lint_config(resolve_layers(layers, "base"))
        self.assertEqual(
            [(f.rule, f.severity, f.key, f.layer) for f in findings],
            [("secret.plaintext", FAIL, "api.token", "base")],
        )

    def test_empty_secret_and_reference_not_flagged(self) -> None:
        layers = {"base": {"a": {"password": ""}, "b": {"secret": "${S}"}}}
        self.assertEqual(lint_config(resolve_layers(layers, "base")), ())

    def test_production_debug_flagged_only_in_production(self) -> None:
        findings = lint_config(resolve_layers(LAYERS, "production"))
        self.assertEqual(
            [(f.rule, f.severity, f.key, f.layer) for f in findings],
            [("debug.production", FAIL, "debug", "production")],
        )
        self.assertEqual(lint_config(resolve_layers(LAYERS, "staging")), ())

    def test_missing_required_key(self) -> None:
        schema = {"db.host": Field("str", required=True)}
        layers = {"base": {"db": {"port": 1}}}
        findings = lint_config(resolve_layers(layers, "base"), schema)
        self.assertEqual(
            [(f.rule, f.severity, f.key, f.layer) for f in findings],
            [("schema.missing_required", FAIL, "db.host", None)],
        )

    def test_unused_override_key_warned(self) -> None:
        schema = {"db.host": Field("str"), "debug": Field("bool")}
        layers = dict(LAYERS, local={"extends": ["staging"], "db": {"pool": 4}})
        findings = lint_config(
            resolve_layers(layers, "local"), schema, override_layers=["local"]
        )
        self.assertEqual(
            [(f.rule, f.severity, f.key, f.layer) for f in findings],
            [("override.unused", WARN, "db.pool", "local")],
        )

    def test_findings_sorted_deterministically(self) -> None:
        layers = {
            "base": {"z": {"token": "t1"}, "a": {"password": "p1"}},
        }
        findings = lint_config(resolve_layers(layers, "base"), {"need": Field("str", True)})
        self.assertEqual(
            [f.key for f in findings], ["a.password", "need", "z.token"]
        )


if __name__ == "__main__":
    unittest.main()
