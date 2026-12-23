import unittest

from repo_ready.config_linter_l23_b04 import (
    ERROR,
    INVALID_VALUE,
    MISSING_REQUIRED_KEY,
    PRODUCTION_DEBUG,
    SECRET_PLAINTEXT,
    UNUSED_OVERRIDE_KEY,
    WARNING,
    Finding,
    lint_config,
)
from repo_ready.config_resolver_l23_b04 import (
    ConfigResolutionError,
    FieldSpec,
    InheritanceCycleError,
    Layer,
    SchemaViolation,
    UnknownLayerError,
    UnresolvedVariableError,
    flatten,
    inheritance_chain,
    interpolate,
    resolve,
    validate_schema,
)


def _matrix() -> list[Layer]:
    return [
        Layer(
            "base",
            {"app": {"name": "shop", "debug": False}, "db": {"host": "localhost", "port": 5432}},
        ),
        Layer("staging", {"db": {"host": "staging-db"}}, extends="base"),
        Layer("staging-override", {"db": {"port": 6432}}, extends="staging"),
    ]


class TestInheritance(unittest.TestCase):
    def test_chain_is_root_first(self) -> None:
        self.assertEqual(
            inheritance_chain(_matrix(), "staging-override"),
            ("base", "staging", "staging-override"),
        )

    def test_cycle_is_detected(self) -> None:
        layers = [
            Layer("a", extends="c"),
            Layer("b", extends="a"),
            Layer("c", extends="b"),
        ]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve(layers, "a")
        self.assertEqual(ctx.exception.cycle, ("a", "c", "b", "a"))

    def test_self_cycle_is_detected(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            inheritance_chain([Layer("a", extends="a")], "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_cycle_above_target_is_detected(self) -> None:
        layers = [Layer("leaf", extends="x"), Layer("x", extends="y"), Layer("y", extends="x")]
        with self.assertRaises(InheritanceCycleError) as ctx:
            inheritance_chain(layers, "leaf")
        self.assertEqual(ctx.exception.cycle, ("x", "y", "x"))

    def test_unknown_parent_and_target(self) -> None:
        with self.assertRaises(UnknownLayerError) as ctx:
            resolve([Layer("env", extends="missing")], "env")
        self.assertEqual(ctx.exception.name, "missing")
        with self.assertRaises(UnknownLayerError):
            resolve(_matrix(), "nope")

    def test_duplicate_layer_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve([Layer("a"), Layer("a")], "a")

    def test_dotted_keys_rejected(self) -> None:
        with self.assertRaises(ConfigResolutionError):
            resolve([Layer("a", {"db.host": "x"})], "a")

    def test_deep_merge_values(self) -> None:
        resolved = resolve(_matrix(), "staging-override")
        self.assertEqual(
            resolved.values,
            {"app": {"name": "shop", "debug": False}, "db": {"host": "staging-db", "port": 6432}},
        )

    def test_layers_are_not_mutated(self) -> None:
        layers = _matrix()
        resolved = resolve(layers, "staging-override")
        resolved.values["db"]["host"] = "changed"
        self.assertEqual(layers[0].values["db"]["host"], "localhost")


class TestProvenance(unittest.TestCase):
    def test_each_leaf_records_last_layer(self) -> None:
        resolved = resolve(_matrix(), "staging-override")
        self.assertEqual(
            resolved.provenance,
            {
                "app.debug": "base",
                "app.name": "base",
                "db.host": "staging",
                "db.port": "staging-override",
            },
        )
        self.assertEqual(list(resolved.provenance), sorted(resolved.provenance))

    def test_scalar_replacing_subtree_drops_child_provenance(self) -> None:
        layers = [
            Layer("base", {"cache": {"ttl": 5, "size": 10}}),
            Layer("prod", {"cache": "disabled"}, extends="base"),
        ]
        resolved = resolve(layers, "prod")
        self.assertEqual(resolved.values, {"cache": "disabled"})
        self.assertEqual(resolved.provenance, {"cache": "prod"})

    def test_subtree_replacing_scalar_drops_scalar_provenance(self) -> None:
        layers = [
            Layer("base", {"cache": "disabled"}),
            Layer("prod", {"cache": {"ttl": 5}}, extends="base"),
        ]
        resolved = resolve(layers, "prod")
        self.assertEqual(resolved.provenance, {"cache.ttl": "prod"})

    def test_lists_replace_wholesale(self) -> None:
        layers = [
            Layer("base", {"hosts": ["a", "b"]}),
            Layer("prod", {"hosts": ["c"]}, extends="base"),
        ]
        resolved = resolve(layers, "prod")
        self.assertEqual(resolved.values, {"hosts": ["c"]})
        self.assertEqual(resolved.provenance, {"hosts": "prod"})

    def test_layer_keys(self) -> None:
        resolved = resolve(_matrix(), "staging-override")
        self.assertEqual(resolved.layer_keys["staging"], ("db.host",))
        self.assertEqual(resolved.layer_keys["base"], ("app.debug", "app.name", "db.host", "db.port"))

    def test_flatten(self) -> None:
        self.assertEqual(flatten({"a": {"b": 1, "c": {}}, "d": [1]}), {"a.b": 1, "d": [1]})


class TestInterpolation(unittest.TestCase):
    def test_whole_reference_keeps_type(self) -> None:
        self.assertEqual(interpolate({"port": "${PORT}"}, {"PORT": 8080}), {"port": 8080})

    def test_embedded_reference_is_rendered(self) -> None:
        result = interpolate({"db": {"url": "pg://${HOST}:${PORT}/x"}}, {"HOST": "h", "PORT": 1})
        self.assertEqual(result, {"db": {"url": "pg://h:1/x"}})

    def test_lists_are_interpolated(self) -> None:
        self.assertEqual(interpolate({"hosts": ["${A}", "b"]}, {"A": "a"}), {"hosts": ["a", "b"]})

    def test_unresolved_variables_fail_closed(self) -> None:
        values = {"db": {"url": "${HOST}:${PORT}"}, "hosts": ["${ZONE}"], "name": "${APP}"}
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate(values, {"APP": "shop", "HOST": "h"})
        self.assertEqual(ctx.exception.unresolved, (("db.url", "PORT"), ("hosts[0]", "ZONE")))
        self.assertIn("db.url: ${PORT}", str(ctx.exception))

    def test_malformed_reference_fails_closed(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate({"a": "${1BAD}", "b": "${}"}, {"1BAD": "x"})
        self.assertEqual(ctx.exception.unresolved, (("a", "1BAD"), ("b", "")))

    def test_non_strings_untouched(self) -> None:
        self.assertEqual(interpolate({"a": 1, "b": None}, {}), {"a": 1, "b": None})


class TestSchema(unittest.TestCase):
    def test_valid_values_pass(self) -> None:
        schema = {
            "name": FieldSpec("str", required=True),
            "port": FieldSpec("int", minimum=1, maximum=65535),
            "ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
            "debug": FieldSpec("bool"),
            "level": FieldSpec("enum", choices=("info", "warn")),
        }
        values = {"name": "x", "port": 80, "ratio": 1, "debug": False, "level": "info"}
        self.assertEqual(validate_schema(values, schema), [])

    def test_violations_sorted_by_path(self) -> None:
        schema = {
            "z_name": FieldSpec("str", required=True),
            "port": FieldSpec("int", minimum=1, maximum=65535),
            "low": FieldSpec("int", minimum=10),
            "ratio": FieldSpec("float"),
            "debug": FieldSpec("bool"),
            "level": FieldSpec("enum", choices=("info", "warn")),
            "optional": FieldSpec("str"),
        }
        values = {"port": 70000, "low": 3, "ratio": True, "debug": "yes", "level": "trace"}
        self.assertEqual(
            [(v.path, v.code) for v in validate_schema(values, schema)],
            [
                ("debug", "type"),
                ("level", "enum"),
                ("low", "range"),
                ("port", "range"),
                ("ratio", "type"),
                ("z_name", "required"),
            ],
        )

    def test_bool_is_not_int_and_enum_is_type_strict(self) -> None:
        self.assertEqual(
            validate_schema({"n": True}, {"n": FieldSpec("int")}),
            [SchemaViolation("n", "type", "expected int, got bool")],
        )
        self.assertEqual(
            [v.code for v in validate_schema({"e": True}, {"e": FieldSpec("enum", choices=(1,))})],
            ["enum"],
        )

    def test_invalid_specs_rejected(self) -> None:
        for kwargs in (
            {"type": "list"},
            {"type": "enum"},
            {"type": "str", "minimum": 1},
            {"type": "int", "minimum": 5, "maximum": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FieldSpec(**kwargs)


class TestLinter(unittest.TestCase):
    def test_clean_config_has_no_findings(self) -> None:
        resolved = resolve(_matrix(), "staging-override")
        self.assertEqual(lint_config(resolved), [])

    def test_secret_plaintext_by_key_name(self) -> None:
        layers = [
            Layer("base", {"db": {"password": "hunter2", "api-key": "${API_KEY}"}}),
            Layer("dev", {"client_secret": "hunter2", "passenger": "bob"}, extends="base"),
        ]
        findings = lint_config(resolve(layers, "dev"), variables={"API_KEY": "x"})
        secrets = [f for f in findings if f.rule == SECRET_PLAINTEXT]
        self.assertEqual(
            [(f.path, f.layer, f.severity) for f in secrets],
            [("client_secret", "dev", ERROR), ("db.password", "base", ERROR)],
        )

    def test_secret_plaintext_by_value_pattern(self) -> None:
        access_key = "AKIA" + "ABCD" * 4
        layers = [Layer("base", {"aws": {"id": access_key}, "note": "plain"})]
        findings = lint_config(resolve(layers, "base"))
        self.assertEqual(
            findings,
            [Finding("aws.id", SECRET_PLAINTEXT, ERROR, "base", "secret-like value is stored in plaintext")],
        )

    def test_empty_secret_not_flagged(self) -> None:
        self.assertEqual(lint_config(resolve([Layer("base", {"token": ""})], "base")), [])

    def test_production_debug(self) -> None:
        layers = [
            Layer("base", {"app": {"debug": False}, "debug_sql": "false"}),
            Layer("prod", {"app": {"debug": True}, "debug_sql": "on"}, extends="base"),
            Layer("staging", {"app": {"debug": True}}, extends="base"),
        ]
        findings = lint_config(resolve(layers, "prod"))
        self.assertEqual(
            [(f.path, f.rule, f.layer) for f in findings],
            [("app.debug", PRODUCTION_DEBUG, "prod"), ("debug_sql", PRODUCTION_DEBUG, "prod")],
        )
        self.assertEqual(lint_config(resolve(layers, "staging")), [])

    def test_production_debug_inherited_and_custom_layers(self) -> None:
        layers = [
            Layer("base", {"debug": 1}),
            Layer("live", {}, extends="base"),
        ]
        self.assertEqual(lint_config(resolve(layers, "live")), [])
        findings = lint_config(resolve(layers, "live"), production_layers=("LIVE",))
        self.assertEqual([(f.path, f.layer) for f in findings], [("debug", "base")])

    def test_missing_required_key(self) -> None:
        schema = {"db.user": FieldSpec("str", required=True), "db.host": FieldSpec("str", required=True)}
        findings = lint_config(resolve(_matrix(), "staging-override"), schema=schema)
        self.assertEqual(
            findings,
            [Finding("db.user", MISSING_REQUIRED_KEY, ERROR, None, "required key is missing")],
        )

    def test_invalid_value_uses_interpolated_value(self) -> None:
        layers = [Layer("base", {"port": "${PORT}"})]
        schema = {"port": FieldSpec("int", maximum=100)}
        resolved = resolve(layers, "base")
        self.assertEqual(lint_config(resolved, schema=schema, variables={"PORT": 80}), [])
        findings = lint_config(resolved, schema=schema, variables={"PORT": 8080})
        self.assertEqual([(f.path, f.rule, f.layer) for f in findings], [("port", INVALID_VALUE, "base")])

    def test_lint_fails_closed_on_unresolved_variable(self) -> None:
        with self.assertRaises(UnresolvedVariableError):
            lint_config(resolve([Layer("base", {"host": "${HOST}"})], "base"))

    def test_unused_override_key(self) -> None:
        layers = _matrix() + [
            Layer(
                "prod-override",
                {"db": {"port": 1, "hots": "typo"}, "app": "replaced", "extra": {"x": 1}, "known": 2},
                extends="staging",
            )
        ]
        findings = lint_config(resolve(layers, "prod-override"), schema={"known": FieldSpec("int")})
        self.assertEqual(
            [(f.path, f.rule, f.severity, f.layer) for f in findings],
            [
                ("db.hots", UNUSED_OVERRIDE_KEY, WARNING, "prod-override"),
                ("extra.x", UNUSED_OVERRIDE_KEY, WARNING, "prod-override"),
            ],
        )

    def test_single_layer_has_no_unused_overrides(self) -> None:
        self.assertEqual(lint_config(resolve([Layer("base", {"anything": 1})], "base")), [])

    def test_findings_sorted_and_deterministic(self) -> None:
        layers = [
            Layer("base", {"z": {"password": "hunter2"}, "debug": False}),
            Layer("production", {"debug": True, "a_new": 1}, extends="base"),
        ]
        schema = {"m.required": FieldSpec("str", required=True)}
        resolved = resolve(layers, "production")
        findings = lint_config(resolved, schema=schema)
        self.assertEqual(
            [(f.path, f.rule) for f in findings],
            [
                ("a_new", UNUSED_OVERRIDE_KEY),
                ("debug", PRODUCTION_DEBUG),
                ("m.required", MISSING_REQUIRED_KEY),
                ("z.password", SECRET_PLAINTEXT),
            ],
        )
        self.assertEqual(findings, lint_config(resolved, schema=schema))


if __name__ == "__main__":
    unittest.main()
