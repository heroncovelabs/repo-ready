import unittest

from repo_ready.config_linter_l23_a04 import (
    ERROR,
    MISSING_REQUIRED_KEY,
    PLAINTEXT_SECRET,
    PRODUCTION_DEBUG,
    SCHEMA_VIOLATION,
    UNUSED_OVERRIDE,
    WARNING,
    Finding,
    is_production,
    lint,
)
from repo_ready.config_resolver_l23_a04 import (
    ConfigError,
    FieldSpec,
    InheritanceCycleError,
    Layer,
    SchemaViolation,
    UnresolvedVariableError,
    flatten,
    inheritance_chain,
    interpolate,
    resolve,
    validate,
)

BASE = Layer("base", {"app": {"name": "svc", "debug": False}, "db": {"host": "localhost", "port": 5432}})
PROD = Layer("prod", {"db": {"host": "db.internal"}}, extends="base")
OVERRIDE = Layer("prod-override", {"db": {"port": 6432}}, extends="prod")


class TestInheritance(unittest.TestCase):
    def test_chain_runs_root_to_target(self) -> None:
        layers = {layer.name: layer for layer in (BASE, PROD, OVERRIDE)}
        self.assertEqual(inheritance_chain(layers, "prod-override"), ("base", "prod", "prod-override"))

    def test_deep_merge(self) -> None:
        resolution = resolve([BASE, PROD, OVERRIDE], "prod-override")
        self.assertEqual(
            resolution.config,
            {"app": {"name": "svc", "debug": False}, "db": {"host": "db.internal", "port": 6432}},
        )
        self.assertEqual(resolution.chain, ("base", "prod", "prod-override"))

    def test_layers_are_not_mutated(self) -> None:
        resolve([BASE, PROD, OVERRIDE], "prod-override")
        self.assertEqual(BASE.values["db"], {"host": "localhost", "port": 5432})

    def test_self_cycle(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve([Layer("a", {}, extends="a")], "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_multi_layer_cycle(self) -> None:
        layers = [
            Layer("base", {}, extends="override"),
            Layer("env", {}, extends="base"),
            Layer("override", {}, extends="env"),
        ]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve(layers, "override")
        self.assertEqual(ctx.exception.cycle, ("override", "env", "base", "override"))
        self.assertIn("override -> env -> base -> override", str(ctx.exception))

    def test_cycle_above_target(self) -> None:
        layers = [Layer("a", {}, extends="b"), Layer("b", {}, extends="a"), Layer("c", {}, extends="a")]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve(layers, "c")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))

    def test_unknown_parent(self) -> None:
        with self.assertRaisesRegex(ConfigError, "unknown layer 'missing'"):
            resolve([Layer("a", {}, extends="missing")], "a")

    def test_duplicate_layer(self) -> None:
        with self.assertRaisesRegex(ConfigError, "duplicate layer"):
            resolve([Layer("a", {}), Layer("a", {})], "a")

    def test_dotted_key_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "invalid key 'a.b'"):
            resolve([Layer("base", {"x": {"a.b": 1}})], "base")


class TestProvenance(unittest.TestCase):
    def test_each_leaf_tracks_last_writer(self) -> None:
        resolution = resolve([BASE, PROD, OVERRIDE], "prod-override")
        self.assertEqual(
            resolution.provenance,
            {"app.debug": "base", "app.name": "base", "db.host": "prod", "db.port": "prod-override"},
        )
        self.assertEqual(list(resolution.provenance), sorted(resolution.provenance))

    def test_scalar_replacing_mapping_drops_child_provenance(self) -> None:
        layers = [Layer("base", {"db": {"host": "h", "port": 1}}), Layer("env", {"db": "sqlite"}, extends="base")]
        resolution = resolve(layers, "env")
        self.assertEqual(resolution.config, {"db": "sqlite"})
        self.assertEqual(resolution.provenance, {"db": "env"})

    def test_mapping_replacing_scalar(self) -> None:
        layers = [Layer("base", {"db": "sqlite"}), Layer("env", {"db": {"host": "h"}}, extends="base")]
        resolution = resolve(layers, "env")
        self.assertEqual(resolution.provenance, {"db.host": "env"})

    def test_lists_are_replaced_as_leaves(self) -> None:
        layers = [Layer("base", {"hosts": ["a", "b"]}), Layer("env", {"hosts": ["c"]}, extends="base")]
        resolution = resolve(layers, "env")
        self.assertEqual(resolution.config, {"hosts": ["c"]})
        self.assertEqual(resolution.provenance, {"hosts": "env"})

    def test_layer_paths(self) -> None:
        resolution = resolve([BASE, PROD], "prod")
        self.assertEqual(resolution.layer_paths["prod"], frozenset({"db.host"}))

    def test_flatten(self) -> None:
        self.assertEqual(flatten({"a": {"b": {"c": 1}}, "d": [1]}), {"a.b.c": 1, "d": [1]})


class TestInterpolation(unittest.TestCase):
    def test_substitutes_variables(self) -> None:
        layers = [Layer("base", {"db": {"url": "postgres://${HOST}:${PORT}/app", "hosts": ["${HOST}"]}})]
        resolution = resolve(layers, "base", {"HOST": "db", "PORT": 5432})
        self.assertEqual(resolution.config["db"], {"url": "postgres://db:5432/app", "hosts": ["db"]})
        self.assertEqual(resolution.raw["db"]["url"], "postgres://${HOST}:${PORT}/app")

    def test_whole_reference_keeps_type(self) -> None:
        self.assertEqual(interpolate({"port": "${PORT}"}, {"PORT": 8080}), {"port": 8080})

    def test_unresolved_variable_fails_closed(self) -> None:
        layers = [Layer("base", {"db": {"host": "${DB_HOST}", "user": "${DB_USER}"}, "hosts": ["${H}"]})]
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve(layers, "base", {"DB_USER": "app"})
        self.assertEqual(ctx.exception.unresolved, (("db.host", "${DB_HOST}"), ("hosts[0]", "${H}")))
        self.assertIn("db.host: ${DB_HOST}", str(ctx.exception))

    def test_unresolved_without_variables(self) -> None:
        with self.assertRaises(UnresolvedVariableError):
            resolve([Layer("base", {"a": "${X}"})], "base")

    def test_malformed_reference(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate({"a": "${not-valid}"}, {"not-valid": "x"})
        self.assertEqual(ctx.exception.unresolved, (("a", "${not-valid}"),))

    def test_unterminated_reference(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate({"a": "pre${OPEN"}, {"OPEN": "x"})
        self.assertEqual(ctx.exception.unresolved, (("a", "${OPEN"),))

    def test_plain_dollar_untouched(self) -> None:
        self.assertEqual(interpolate({"a": "$5 and $HOME"}, {}), {"a": "$5 and $HOME"})


class TestSchema(unittest.TestCase):
    def test_valid_config(self) -> None:
        schema = {
            "name": FieldSpec("str", required=True),
            "port": FieldSpec("int", minimum=1, maximum=65535),
            "ratio": FieldSpec("float", minimum=0, maximum=1),
            "debug": FieldSpec("bool"),
            "level": FieldSpec("enum", choices=("info", "warn")),
        }
        config = {"name": "svc", "port": 80, "ratio": 1, "debug": False, "level": "info"}
        self.assertEqual(validate(config, schema), ())

    def test_violations_sorted_by_path(self) -> None:
        schema = {
            "z.name": FieldSpec("str", required=True),
            "port": FieldSpec("int", minimum=1, maximum=65535),
            "ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
            "debug": FieldSpec("bool"),
            "level": FieldSpec("enum", choices=("info", "warn")),
            "count": FieldSpec("int"),
            "low": FieldSpec("int", minimum=10),
        }
        config = {"port": 70000, "ratio": "0.5", "debug": "yes", "level": "trace", "count": True, "low": 3}
        self.assertEqual(
            [(v.path, v.kind) for v in validate(config, schema)],
            [
                ("count", "type"),
                ("debug", "type"),
                ("level", "enum"),
                ("low", "range"),
                ("port", "range"),
                ("ratio", "type"),
                ("z.name", "required"),
            ],
        )

    def test_optional_missing_key_is_fine(self) -> None:
        self.assertEqual(validate({}, {"a": FieldSpec("str")}), ())

    def test_mapping_where_leaf_expected(self) -> None:
        self.assertEqual(
            validate({"db": {"host": "h"}}, {"db": FieldSpec("str")}),
            (SchemaViolation("db", "type", "expected str, got dict"),),
        )

    def test_invalid_specs(self) -> None:
        for kwargs in (
            {"type": "list"},
            {"type": "enum"},
            {"type": "str", "choices": ("a",)},
            {"type": "bool", "minimum": 1},
            {"type": "int", "minimum": 5, "maximum": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ConfigError):
                FieldSpec(**kwargs)


class TestLinter(unittest.TestCase):
    def test_plaintext_secret_by_key(self) -> None:
        layers = [Layer("base", {"db": {"password": "hunter2", "api_token": "${TOKEN}"}})]
        findings = lint(resolve(layers, "base", {"TOKEN": "t"}))
        self.assertEqual(
            findings,
            [Finding(PLAINTEXT_SECRET, ERROR, "db.password", "base",
                     "secret-like value is stored in plaintext; use a ${VAR} reference")],
        )

    def test_plaintext_secret_by_value_pattern(self) -> None:
        access_key = "AKIA" + "ABCD" * 4
        layers = [Layer("base", {}), Layer("dev", {"aws": {"id": access_key}}, extends="base")]
        findings = lint(resolve(layers, "dev"), {"aws.id": FieldSpec("str")})
        self.assertEqual([(f.rule, f.path, f.layer) for f in findings], [(PLAINTEXT_SECRET, "aws.id", "dev")])

    def test_empty_and_non_string_secrets_ignored(self) -> None:
        layers = [Layer("base", {"password": "", "token_ttl": 30})]
        self.assertEqual(lint(resolve(layers, "base")), [])

    def test_production_debug_flag(self) -> None:
        layers = [BASE, Layer("prod", {"app": {"debug": True}, "db": {"sql_debug": "on"}}, extends="base")]
        schema = {"db.sql_debug": FieldSpec("str")}
        findings = lint(resolve(layers, "prod"), schema)
        self.assertEqual(
            [(f.rule, f.severity, f.path, f.layer) for f in findings],
            [(PRODUCTION_DEBUG, ERROR, "app.debug", "prod"), (PRODUCTION_DEBUG, ERROR, "db.sql_debug", "prod")],
        )

    def test_debug_allowed_outside_production(self) -> None:
        layers = [BASE, Layer("dev", {"app": {"debug": True}}, extends="base")]
        self.assertEqual(lint(resolve(layers, "dev")), [])

    def test_production_can_be_forced(self) -> None:
        layers = [Layer("base", {"debug": 1})]
        self.assertEqual([f.rule for f in lint(resolve(layers, "base"), production=True)], [PRODUCTION_DEBUG])
        self.assertEqual(lint(resolve([Layer("prod", {"debug": True})], "prod"), production=False), [])

    def test_is_production(self) -> None:
        self.assertTrue(is_production(("base", "prod-override")))
        self.assertTrue(is_production(("Production",)))
        self.assertFalse(is_production(("base", "preprod", "products")))

    def test_missing_required_key(self) -> None:
        schema = {"db.user": FieldSpec("str", required=True), "db.host": FieldSpec("str", required=True)}
        findings = lint(resolve([BASE], "base"), schema)
        self.assertEqual(
            findings, [Finding(MISSING_REQUIRED_KEY, ERROR, "db.user", None, "required key is missing")]
        )

    def test_schema_violation_carries_provenance(self) -> None:
        findings = lint(resolve([BASE, PROD], "prod"), {"db.port": FieldSpec("int", maximum=1000)})
        self.assertEqual(
            [(f.rule, f.path, f.layer) for f in findings], [(SCHEMA_VIOLATION, "db.port", "base")]
        )

    def test_unused_override_key(self) -> None:
        layers = [
            BASE,
            Layer("prod", {"db": {"hots": "typo"}, "cache": {"ttl": 5}}, extends="base"),
            Layer("prod-override", {"db": {"hots": "again"}, "extra": 1}, extends="prod"),
        ]
        findings = lint(resolve(layers, "prod-override"), {"cache.ttl": FieldSpec("int")})
        self.assertEqual(
            [(f.rule, f.severity, f.path, f.layer) for f in findings],
            [(UNUSED_OVERRIDE, WARNING, "db.hots", "prod"), (UNUSED_OVERRIDE, WARNING, "extra", "prod-override")],
        )

    def test_findings_sorted_deterministically(self) -> None:
        layers = [
            Layer("base", {"app": {"debug": False}, "secret": "${S}"}),
            Layer("prod", {"app": {"debug": True}, "zeta": 1, "alpha": 2, "secret": "hunter2"}, extends="base"),
        ]
        schema = {"needed": FieldSpec("int", required=True)}
        first = lint(resolve(layers, "prod", {"S": "x"}), schema)
        second = lint(resolve(list(reversed(layers)), "prod", {"S": "x"}), schema)
        self.assertEqual(first, second)
        self.assertEqual(
            [(f.severity, f.path, f.rule) for f in first],
            [
                (ERROR, "app.debug", PRODUCTION_DEBUG),
                (ERROR, "needed", MISSING_REQUIRED_KEY),
                (ERROR, "secret", PLAINTEXT_SECRET),
                (WARNING, "alpha", UNUSED_OVERRIDE),
                (WARNING, "zeta", UNUSED_OVERRIDE),
            ],
        )


if __name__ == "__main__":
    unittest.main()
