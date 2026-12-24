import unittest

from repo_ready.config_linter_l23_c04 import ERROR, WARNING, LintFinding, lint_config
from repo_ready.config_resolver_l23_c04 import (
    ConfigError,
    FieldSpec,
    InheritanceCycleError,
    Layer,
    SchemaViolation,
    UnknownLayerError,
    UnresolvedVariableError,
    resolve_chain,
    resolve_config,
    validate_config,
)

# Credential-shaped literals are assembled from parts so no full token sits in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
PRIVATE_KEY_HEADER = "-----BEGIN RSA " + "PRIVATE KEY-----"
PASSWORD = "hunter2"


def layer_map(*layers: Layer) -> dict[str, Layer]:
    return {layer.name: layer for layer in layers}


BASE = Layer("base", {"app": {"name": "shop", "port": 8000, "debug": False}, "db": {"host": "localhost", "pool": 5}})
PROD = Layer("production", {"app": {"port": 443}, "db": {"host": "db.internal"}}, extends="base")
HOTFIX = Layer("hotfix", {"db": {"pool": 20}}, extends="production")
LAYERS = layer_map(BASE, PROD, HOTFIX)


class TestInheritance(unittest.TestCase):
    def test_chain_runs_from_root_to_target(self) -> None:
        self.assertEqual(resolve_chain(LAYERS, "hotfix"), ["base", "production", "hotfix"])
        self.assertEqual(resolve_chain(LAYERS, "base"), ["base"])

    def test_deep_merge_keeps_untouched_siblings(self) -> None:
        resolved = resolve_config(LAYERS, "hotfix")
        self.assertEqual(
            resolved.values,
            {"app": {"name": "shop", "port": 443, "debug": False}, "db": {"host": "db.internal", "pool": 20}},
        )
        self.assertEqual(resolved.chain, ("base", "production", "hotfix"))

    def test_merge_does_not_mutate_layers(self) -> None:
        resolve_config(LAYERS, "hotfix")
        self.assertEqual(BASE.values["db"], {"host": "localhost", "pool": 5})

    def test_self_cycle(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain(layer_map(Layer("a", {}, extends="a")), "a")
        self.assertEqual(ctx.exception.cycle, ["a", "a"])

    def test_multi_layer_cycle_reports_loop(self) -> None:
        layers = layer_map(
            Layer("entry", {}, extends="a"), Layer("a", {}, extends="b"), Layer("b", {}, extends="c"), Layer("c", {}, extends="a")
        )
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config(layers, "entry")
        self.assertEqual(ctx.exception.cycle, ["a", "b", "c", "a"])
        self.assertIn("a -> b -> c -> a", str(ctx.exception))

    def test_unknown_parent_and_target(self) -> None:
        with self.assertRaisesRegex(UnknownLayerError, "'missing'.*extended by 'child'"):
            resolve_chain(layer_map(Layer("child", {}, extends="missing")), "child")
        with self.assertRaises(UnknownLayerError):
            resolve_chain(LAYERS, "staging")

    def test_dotted_keys_are_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            resolve_config(layer_map(Layer("base", {"a.b": 1})), "base")


class TestProvenance(unittest.TestCase):
    def test_each_leaf_records_last_setting_layer(self) -> None:
        self.assertEqual(
            resolve_config(LAYERS, "hotfix").provenance,
            {
                "app.debug": "base",
                "app.name": "base",
                "app.port": "production",
                "db.host": "production",
                "db.pool": "hotfix",
            },
        )

    def test_scalar_replacing_mapping_drops_child_provenance(self) -> None:
        layers = layer_map(
            Layer("base", {"cache": {"ttl": 60, "size": 10}}), Layer("env", {"cache": "disabled"}, extends="base")
        )
        self.assertEqual(resolve_config(layers, "env").provenance, {"cache": "env"})

    def test_mapping_replacing_scalar_tracks_new_leaves(self) -> None:
        layers = layer_map(Layer("base", {"cache": "off"}), Layer("env", {"cache": {"ttl": 30}}, extends="base"))
        resolved = resolve_config(layers, "env")
        self.assertEqual(resolved.values, {"cache": {"ttl": 30}})
        self.assertEqual(resolved.provenance, {"cache.ttl": "env"})


class TestInterpolation(unittest.TestCase):
    def test_variables_are_expanded_in_nested_strings_and_lists(self) -> None:
        layers = layer_map(Layer("base", {"db": {"url": "postgres://${DB_HOST}:${DB_PORT}/app"}, "hosts": ["${DB_HOST}"]}))
        resolved = resolve_config(layers, "base", {"DB_HOST": "db", "DB_PORT": "5432"})
        self.assertEqual(resolved.values, {"db": {"url": "postgres://db:5432/app"}, "hosts": ["db"]})
        self.assertEqual(resolved.raw["db"]["url"], "postgres://${DB_HOST}:${DB_PORT}/app")

    def test_unresolved_variable_fails_closed_with_path_and_layer(self) -> None:
        layers = layer_map(Layer("base", {"db": {"host": "x"}}), Layer("env", {"db": {"password": "${DB_PASS}"}}, extends="base"))
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve_config(layers, "env", {})
        self.assertEqual((ctx.exception.variable, ctx.exception.path, ctx.exception.layer), ("DB_PASS", "db.password", "env"))

    def test_overridden_reference_is_not_expanded(self) -> None:
        layers = layer_map(Layer("base", {"token": "${TOKEN}"}), Layer("env", {"token": "${OTHER}"}, extends="base"))
        self.assertEqual(resolve_config(layers, "env", {"OTHER": "ok"}).values, {"token": "ok"})

    def test_linter_propagates_unresolved_variable(self) -> None:
        with self.assertRaises(UnresolvedVariableError):
            lint_config(layer_map(Layer("base", {"url": "${MISSING}"})), "base")


class TestSchemaValidation(unittest.TestCase):
    def test_types_enum_range_and_required(self) -> None:
        schema = {
            "name": FieldSpec("str"),
            "port": FieldSpec("int", minimum=1, maximum=65535),
            "ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
            "debug": FieldSpec("bool"),
            "level": FieldSpec("enum", choices=("debug", "info")),
            "db.host": FieldSpec("str", required=True),
        }
        values = {"name": 3, "port": 70000, "ratio": -0.5, "debug": "yes", "level": "trace"}
        self.assertEqual(
            [(v.path, v.message) for v in validate_config(values, schema)],
            [
                ("db.host", "required key is missing"),
                ("debug", "expected bool, got str"),
                ("level", "expected one of ['debug', 'info'], got 'trace'"),
                ("name", "expected str, got int"),
                ("port", "value 70000 is above maximum 65535"),
                ("ratio", "value -0.5 is below minimum 0.0"),
            ],
        )

    def test_valid_values_pass_and_bool_is_not_int(self) -> None:
        schema = {"port": FieldSpec("int"), "ratio": FieldSpec("float"), "flag": FieldSpec("bool")}
        self.assertEqual(validate_config({"port": 80, "ratio": 1, "flag": True}, schema), [])
        self.assertEqual(
            validate_config({"port": True}, schema), [SchemaViolation("port", "expected int, got bool")]
        )

    def test_optional_missing_key_is_fine(self) -> None:
        self.assertEqual(validate_config({}, {"port": FieldSpec("int")}), [])

    def test_invalid_specs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FieldSpec("list")
        with self.assertRaises(ValueError):
            FieldSpec("enum")


class TestLinter(unittest.TestCase):
    def rules(self, findings: list[LintFinding]) -> list[tuple[str, str]]:
        return [(f.path, f.rule) for f in findings]

    def test_clean_config_has_no_findings(self) -> None:
        schema = {"app.port": FieldSpec("int", required=True)}
        self.assertEqual(lint_config(LAYERS, "hotfix", schema), [])

    def test_secret_named_plaintext_value(self) -> None:
        layers = layer_map(
            Layer("base", {"db": {"password": PASSWORD, "api_key": "${API_KEY}"}}),
            Layer("env", {"db": {"password": "${DB_PASSWORD}"}}, extends="base"),
        )
        findings = lint_config(layers, "env", variables={"API_KEY": "k", "DB_PASSWORD": "p"})
        # The overridden plaintext is still committed in the base layer.
        self.assertEqual(
            findings,
            [LintFinding("db.password", "secret-plaintext", ERROR, "base", "secret-like value stored in plaintext")],
        )

    def test_secret_token_shapes_under_any_key(self) -> None:
        layers = layer_map(Layer("base", {"aws": {"id": AWS_KEY}, "tls": {"pem": PRIVATE_KEY_HEADER}, "note": "plain"}))
        self.assertEqual(self.rules(lint_config(layers, "base")), [("aws.id", "secret-plaintext"), ("tls.pem", "secret-plaintext")])

    def test_production_debug_flag(self) -> None:
        layers = layer_map(
            Layer("base", {"app": {"debug": False}}),
            Layer("production", {"app": {"debug": True}}, extends="base"),
            Layer("staging", {"app": {"debug": True}}, extends="base"),
        )
        self.assertEqual(
            lint_config(layers, "production"),
            [LintFinding("app.debug", "production-debug", ERROR, "production", "debug flag enabled in production")],
        )
        self.assertEqual(lint_config(layers, "staging"), [])

    def test_production_debug_inherited_and_string_values(self) -> None:
        layers = layer_map(
            Layer("base", {"debug_mode": "true", "sql": {"debug": "off"}}),
            Layer("prod", {"name": "x"}, extends="base"),
        )
        findings = [f for f in lint_config(layers, "prod") if f.rule == "production-debug"]
        self.assertEqual([(f.path, f.layer) for f in findings], [("debug_mode", "base")])

    def test_missing_required_and_schema_invalid(self) -> None:
        schema = {"db.user": FieldSpec("str", required=True), "db.pool": FieldSpec("int", maximum=10)}
        findings = lint_config(LAYERS, "hotfix", schema)
        self.assertEqual(
            findings,
            [
                LintFinding("db.pool", "schema-invalid", ERROR, "hotfix", "value 20 is above maximum 10"),
                LintFinding("db.user", "missing-required", ERROR, None, "required key is missing"),
            ],
        )

    def test_unused_override_key(self) -> None:
        layers = layer_map(
            Layer("base", {"db": {"host": "h"}}),
            Layer("env", {"db": {"hots": "typo", "host": "h2"}, "feature": {"beta": True}}, extends="base"),
        )
        findings = lint_config(layers, "env", schema={"feature.beta": FieldSpec("bool")})
        self.assertEqual(
            findings,
            [
                LintFinding(
                    "db.hots", "unused-override", WARNING, "env", "override key is not defined by any parent layer or the schema"
                )
            ],
        )

    def test_root_layer_keys_are_never_unused(self) -> None:
        self.assertEqual(lint_config(layer_map(Layer("base", {"anything": 1})), "base"), [])

    def test_findings_are_sorted_and_deterministic(self) -> None:
        layers = layer_map(
            Layer("base", {"z": {"secret": PASSWORD}, "app": {"debug": False}}),
            Layer("production", {"app": {"debug": True}, "extra": 1, "a": {"token": PASSWORD}}, extends="base"),
        )
        schema = {"m.required": FieldSpec("str", required=True), "a.token": FieldSpec("str")}
        first = lint_config(layers, "production", schema)
        self.assertEqual(first, lint_config(dict(reversed(list(layers.items()))), "production", schema))
        self.assertEqual(
            [(f.path, f.rule, f.severity, f.layer) for f in first],
            [
                ("a.token", "secret-plaintext", ERROR, "production"),
                ("app.debug", "production-debug", ERROR, "production"),
                ("extra", "unused-override", WARNING, "production"),
                ("m.required", "missing-required", ERROR, None),
                ("z.secret", "secret-plaintext", ERROR, "base"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
