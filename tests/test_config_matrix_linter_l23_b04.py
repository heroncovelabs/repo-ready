import unittest

from repo_ready.config_linter_l23_b04 import Finding, lint_config
from repo_ready.config_resolver_l23_b04 import (
    ConfigError,
    FieldSpec,
    InheritanceCycleError,
    Layer,
    SchemaViolation,
    UnknownLayerError,
    UnresolvedVariableError,
    resolve_config,
    validate_schema,
)


def _matrix() -> list[Layer]:
    return [
        Layer("base", {"app": {"name": "shop", "debug": False, "port": 8000}, "db": {"host": "localhost", "pool": 5}}),
        Layer("prod", {"app": {"port": 443}, "db": {"host": "db.internal"}}, extends="base"),
        Layer("prod-override", {"db": {"pool": 20}}, extends="prod"),
    ]


class TestInheritance(unittest.TestCase):
    def test_deep_merge_base_environment_override(self) -> None:
        resolved = resolve_config(_matrix(), "prod-override")
        self.assertEqual(resolved.chain_names, ("base", "prod", "prod-override"))
        self.assertEqual(
            resolved.values,
            {"app": {"name": "shop", "debug": False, "port": 443}, "db": {"host": "db.internal", "pool": 20}},
        )

    def test_provenance_tracks_layer_setting_each_leaf(self) -> None:
        resolved = resolve_config(_matrix(), "prod-override")
        self.assertEqual(
            resolved.provenance,
            {
                "app.debug": "base",
                "app.name": "base",
                "app.port": "prod",
                "db.host": "prod",
                "db.pool": "prod-override",
            },
        )
        self.assertEqual(list(resolved.provenance), sorted(resolved.provenance))

    def test_replacing_subtree_drops_stale_provenance(self) -> None:
        layers = [
            Layer("base", {"cache": {"host": "a", "port": 1}}),
            Layer("env", {"cache": "disabled"}, extends="base"),
            Layer("over", {"cache": {"ttl": 30}}, extends="env"),
        ]
        resolved = resolve_config(layers, "over")
        self.assertEqual(resolved.values, {"cache": {"ttl": 30}})
        self.assertEqual(resolved.provenance, {"cache.ttl": "over"})

    def test_layers_are_not_mutated(self) -> None:
        layers = _matrix()
        resolve_config(layers, "prod-override")
        self.assertEqual(layers[0].values["db"], {"host": "localhost", "pool": 5})

    def test_cycle_is_detected(self) -> None:
        layers = [
            Layer("base", {}, extends="override"),
            Layer("env", {}, extends="base"),
            Layer("override", {}, extends="env"),
        ]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config(layers, "override")
        self.assertEqual(ctx.exception.cycle, ("override", "env", "base", "override"))

    def test_self_cycle_is_detected(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config([Layer("loop", {}, extends="loop")], "loop")
        self.assertEqual(ctx.exception.cycle, ("loop", "loop"))

    def test_unknown_parent_and_target(self) -> None:
        with self.assertRaises(UnknownLayerError):
            resolve_config([Layer("env", {}, extends="missing")], "env")
        with self.assertRaises(UnknownLayerError):
            resolve_config([], "env")

    def test_duplicate_layer_and_dotted_key_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            resolve_config([Layer("base", {}), Layer("base", {})], "base")
        with self.assertRaises(ConfigError):
            resolve_config([Layer("base", {"a.b": 1})], "base")


class TestInterpolation(unittest.TestCase):
    def test_variables_are_substituted(self) -> None:
        layers = [Layer("base", {"db": {"url": "postgres://${DB_HOST}:${DB_PORT}/app", "hosts": ["${DB_HOST}"]}})]
        resolved = resolve_config(layers, "base", {"DB_HOST": "db", "DB_PORT": "5432"})
        self.assertEqual(resolved.values["db"], {"url": "postgres://db:5432/app", "hosts": ["db"]})
        self.assertEqual(resolved.raw["db"]["url"], "postgres://${DB_HOST}:${DB_PORT}/app")

    def test_unresolved_variables_fail_closed(self) -> None:
        layers = [Layer("base", {"b": "${MISSING_B}", "a": {"x": "${MISSING_A}-${OK}"}})]
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve_config(layers, "base", {"OK": "1"})
        self.assertEqual(ctx.exception.missing, (("a.x", "MISSING_A"), ("b", "MISSING_B")))

    def test_malformed_reference_fails_closed(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve_config([Layer("base", {"k": "prefix-${1BAD}"})], "base", {})
        self.assertEqual(ctx.exception.missing, (("k", "${1BAD}"),))


class TestSchema(unittest.TestCase):
    def test_typed_schema_validation(self) -> None:
        schema = {
            "name": FieldSpec("str", required=True),
            "port": FieldSpec("int", minimum=1, maximum=65535),
            "ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
            "debug": FieldSpec("bool"),
            "level": FieldSpec("enum", choices=("info", "warn")),
            "region": FieldSpec("str", required=True),
            "optional": FieldSpec("int"),
        }
        values = {"name": 7, "port": 70000, "ratio": -0.5, "debug": 1, "level": "trace"}
        self.assertEqual(
            validate_schema(values, schema),
            [
                SchemaViolation("debug", "expected bool, got int"),
                SchemaViolation("level", "expected one of ['info', 'warn'], got 'trace'"),
                SchemaViolation("name", "expected str, got int"),
                SchemaViolation("port", "value 70000 is above maximum 65535"),
                SchemaViolation("ratio", "value -0.5 is below minimum 0.0"),
                SchemaViolation("region", "required key is missing"),
            ],
        )

    def test_valid_values_pass_and_bool_is_not_int(self) -> None:
        schema = {"a.port": FieldSpec("int"), "a.ratio": FieldSpec("float"), "a.on": FieldSpec("bool")}
        self.assertEqual(validate_schema({"a": {"port": 80, "ratio": 1, "on": True}}, schema), [])
        self.assertEqual(
            validate_schema({"a": {"port": True}}, schema), [SchemaViolation("a.port", "expected int, got bool")]
        )

    def test_invalid_field_specs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FieldSpec("list")
        with self.assertRaises(ValueError):
            FieldSpec("enum")
        with self.assertRaises(ValueError):
            FieldSpec("str", minimum=1)


class TestLinter(unittest.TestCase):
    def test_secret_named_plaintext_value_flagged(self) -> None:
        layers = [
            Layer("base", {"db": {"password": "${DB_PASSWORD}", "user": "app"}}),
            Layer("dev", {"db": {"password": "hunter2"}, "api_key": ""}, extends="base"),
        ]
        resolved = resolve_config(layers, "dev", {"DB_PASSWORD": "x"})
        self.assertEqual(
            [f for f in lint_config(resolved) if f.rule == "secret-plaintext"],
            [
                Finding(
                    "secret-plaintext",
                    "error",
                    "db.password",
                    "dev",
                    "secret-named key holds a plaintext value; use a ${VAR} reference",
                )
            ],
        )

    def test_secret_reference_and_interpolated_value_not_flagged(self) -> None:
        layers = [Layer("base", {"service": {"auth_token": "${TOKEN}"}})]
        resolved = resolve_config(layers, "base", {"TOKEN": "hunter2"})
        self.assertEqual(lint_config(resolved), [])

    def test_credential_shaped_value_flagged_under_any_key(self) -> None:
        layers = [Layer("base", {"aws": {"id": "AKIA" + "ABCD" * 4}})]
        findings = lint_config(resolve_config(layers, "base"))
        self.assertEqual(
            findings, [Finding("secret-plaintext", "error", "aws.id", "base", "value looks like a plaintext credential")]
        )

    def test_production_debug_flag_flagged(self) -> None:
        layers = [
            Layer("base", {"app": {"debug": False, "sql_debug": "${SQL_DEBUG}"}}),
            Layer("prod", {"app": {"debug": True}}, extends="base"),
        ]
        resolved = resolve_config(layers, "prod", {"SQL_DEBUG": "yes"})
        self.assertEqual(lint_config(resolved), [])
        self.assertEqual(
            lint_config(resolved, production=True),
            [
                Finding("production-debug", "error", "app.debug", "prod", "debug flag is enabled in a production configuration"),
                Finding(
                    "production-debug", "error", "app.sql_debug", "base", "debug flag is enabled in a production configuration"
                ),
            ],
        )

    def test_missing_required_keys_flagged(self) -> None:
        resolved = resolve_config([Layer("base", {"app": {"name": "shop"}})], "base")
        schema = {
            "app.name": FieldSpec("str", required=True),
            "db.url": FieldSpec("str", required=True),
            "app.region": FieldSpec("str", required=True),
            "app.port": FieldSpec("int"),
        }
        self.assertEqual(
            lint_config(resolved, schema),
            [
                Finding("missing-required", "error", "app.region", None, "required key is not set by any layer"),
                Finding("missing-required", "error", "db.url", None, "required key is not set by any layer"),
            ],
        )

    def test_unused_override_keys_flagged(self) -> None:
        layers = [
            Layer("base", {"db": {"host": "a", "pool": 5}}),
            Layer("staging", {"cache": {"ttl": 10}}, extends="base"),
            Layer("hotfix", {"db": {"pool": 9, "pooll": 9}, "cache": {"ttl": 1}, "feature": {"beta": True}}, extends="staging"),
        ]
        resolved = resolve_config(layers, "hotfix")
        message = "override key does not override any inherited or declared key"
        self.assertEqual(
            lint_config(resolved),
            [
                Finding("unused-override", "warning", "db.pooll", "hotfix", message),
                Finding("unused-override", "warning", "feature.beta", "hotfix", message),
            ],
        )
        self.assertEqual(
            lint_config(resolved, {"feature.beta": FieldSpec("bool")}),
            [Finding("unused-override", "warning", "db.pooll", "hotfix", message)],
        )

    def test_single_layer_has_no_override(self) -> None:
        self.assertEqual(lint_config(resolve_config([Layer("base", {"x": 1})], "base")), [])

    def test_findings_are_deterministic_and_sorted(self) -> None:
        layers = [
            Layer("base", {"z": {"secret": "hunter2"}, "debug": True}),
            Layer("prod", {"a": {"extra": 1}, "debug": True}, extends="base"),
        ]
        schema = {"m.required": FieldSpec("str", required=True)}
        resolved = resolve_config(layers, "prod")
        first = lint_config(resolved, schema, production=True)
        self.assertEqual(first, lint_config(resolved, schema, production=True))
        self.assertEqual(
            [(f.path, f.rule, f.severity, f.layer) for f in first],
            [
                ("a.extra", "unused-override", "warning", "prod"),
                ("debug", "production-debug", "error", "prod"),
                ("m.required", "missing-required", "error", None),
                ("z.secret", "secret-plaintext", "error", "base"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
