import unittest

from repo_ready.config_linter_l23_c04 import LintFinding, lint_config
from repo_ready.config_resolver_l23_c04 import (
    ConfigResolutionError,
    FieldSpec,
    InheritanceCycleError,
    Layer,
    UnresolvedReference,
    UnresolvedVariableError,
    flatten,
    resolve,
    validate_schema,
)


def stack(env: str = "production", env_values=None, override_values=None) -> list[Layer]:
    """A base -> environment -> override chain ending at layer ``override``."""
    return [
        Layer("base", "base", {"db": {"host": "localhost", "port": 5432}, "log": {"level": "info"}}),
        Layer(env, "environment", env_values or {}, extends="base"),
        Layer("override", "override", override_values or {}, extends=env),
    ]


def summary(findings: list[LintFinding]) -> list[tuple[str, str, str, str | None]]:
    return [(f.rule, f.severity, f.path, f.layer) for f in findings]


class TestInheritance(unittest.TestCase):
    def test_deep_merge_base_environment_override(self) -> None:
        layers = stack(
            env_values={"db": {"host": "db.internal"}, "features": ["a", "b"]},
            override_values={"db": {"port": 6432}, "features": ["c"]},
        )
        resolved = resolve(layers, "override")
        self.assertEqual([layer.name for layer in resolved.chain], ["base", "production", "override"])
        self.assertEqual(
            resolved.values,
            {"db": {"host": "db.internal", "port": 6432}, "log": {"level": "info"}, "features": ["c"]},
        )

    def test_provenance_tracks_layer_of_each_leaf(self) -> None:
        layers = stack(env_values={"db": {"host": "db.internal"}}, override_values={"db": {"port": 6432}})
        resolved = resolve(layers, "override")
        self.assertEqual(
            resolved.provenance,
            {"db.host": "production", "db.port": "override", "log.level": "base"},
        )
        self.assertEqual(list(resolved.provenance), sorted(resolved.provenance))

    def test_scalar_replacing_mapping_drops_stale_provenance(self) -> None:
        layers = stack(env_values={"db": "sqlite:///tmp.db"}, override_values={"log": {"level": {"root": "warn"}}})
        resolved = resolve(layers, "override")
        self.assertEqual(resolved.values["db"], "sqlite:///tmp.db")
        self.assertEqual(resolved.provenance, {"db": "production", "log.level.root": "override"})

    def test_resolving_intermediate_layer(self) -> None:
        resolved = resolve(stack(env_values={"db": {"host": "x"}}), "production")
        self.assertEqual(resolved.provenance["db.host"], "production")
        self.assertEqual(len(resolved.chain), 2)

    def test_layers_are_not_mutated(self) -> None:
        layers = stack(override_values={"db": {"port": 1}})
        resolve(layers, "override")
        self.assertEqual(layers[0].values["db"], {"host": "localhost", "port": 5432})

    def test_two_layer_cycle(self) -> None:
        layers = [Layer("a", "base", {}, extends="b"), Layer("b", "base", {}, extends="a")]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve(layers, "a")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))

    def test_self_cycle(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve([Layer("a", "base", {}, extends="a")], "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_cycle_reached_from_outside(self) -> None:
        layers = [
            Layer("top", "override", {}, extends="x"),
            Layer("x", "environment", {}, extends="y"),
            Layer("y", "environment", {}, extends="x"),
        ]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve(layers, "top")
        self.assertEqual(ctx.exception.cycle, ("x", "y", "x"))

    def test_unknown_parent(self) -> None:
        with self.assertRaisesRegex(ConfigResolutionError, "unknown layer 'missing'"):
            resolve([Layer("a", "base", {}, extends="missing")], "a")

    def test_duplicate_layer_names(self) -> None:
        with self.assertRaisesRegex(ConfigResolutionError, "duplicate layer"):
            resolve([Layer("a", "base", {}), Layer("a", "base", {})], "a")

    def test_roles_must_not_run_backwards(self) -> None:
        layers = [Layer("o", "override", {}), Layer("e", "environment", {}, extends="o")]
        with self.assertRaisesRegex(ConfigResolutionError, "cannot extend"):
            resolve(layers, "e")

    def test_unknown_role(self) -> None:
        with self.assertRaises(ValueError):
            Layer("a", "staging", {})

    def test_dotted_keys_are_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigResolutionError, "invalid key"):
            resolve([Layer("a", "base", {"db.host": "x"})], "a")

    def test_flatten(self) -> None:
        self.assertEqual(flatten({"a": {"b": 1, "c": {"d": 2}}, "e": []}), {"a.b": 1, "a.c.d": 2, "e": []})


class TestInterpolation(unittest.TestCase):
    def test_variables_are_substituted(self) -> None:
        layers = [Layer("base", "base", {"db": {"url": "postgres://${HOST}:${PORT}/app", "port": "${PORT}"}})]
        resolved = resolve(layers, "base", {"HOST": "db", "PORT": 5432})
        self.assertEqual(resolved.values["db"], {"url": "postgres://db:5432/app", "port": 5432})
        self.assertEqual(resolved.raw_values["db"]["port"], "${PORT}")

    def test_unresolved_variable_fails_closed(self) -> None:
        layers = stack(env_values={"db": {"host": "${DB_HOST}"}}, override_values={"log": {"level": "${LEVEL}"}})
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve(layers, "override", {"LEVEL": "debug"})
        self.assertEqual(ctx.exception.unresolved, (UnresolvedReference("db.host", "production", "${DB_HOST}"),))

    def test_all_unresolved_references_are_reported_sorted(self) -> None:
        layers = [Layer("base", "base", {"b": "${Y}", "a": "${X}-${Z}"})]
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve(layers, "base")
        self.assertEqual(
            [(u.path, u.reference) for u in ctx.exception.unresolved],
            [("a", "${X}"), ("a", "${Z}"), ("b", "${Y}")],
        )

    def test_malformed_references_fail_closed(self) -> None:
        for text in ("${}", "${not valid}", "${UNCLOSED"):
            with self.subTest(text=text), self.assertRaises(UnresolvedVariableError):
                resolve([Layer("base", "base", {"k": text})], "base", {"UNCLOSED": "x"})


class TestSchemaValidation(unittest.TestCase):
    def test_valid_config_has_no_violations(self) -> None:
        layers = [Layer("base", "base", {"name": "app", "port": 80, "ratio": 1, "debug": False, "mode": "fast"})]
        schema = {
            "name": FieldSpec("str", required=True),
            "port": FieldSpec("int", minimum=1, maximum=65535),
            "ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
            "debug": FieldSpec("bool"),
            "mode": FieldSpec("enum", choices=("fast", "safe")),
            "optional": FieldSpec("str"),
        }
        self.assertEqual(validate_schema(resolve(layers, "base"), schema), [])

    def test_violations_are_typed_and_sorted(self) -> None:
        layers = [
            Layer("base", "base", {"name": 3, "port": 0, "ratio": 1.5, "debug": "yes", "count": True, "mode": "x"}),
            Layer("prod", "environment", {"port": 70000}, extends="base"),
        ]
        schema = {
            "port": FieldSpec("int", minimum=1, maximum=65535),
            "name": FieldSpec("str"),
            "ratio": FieldSpec("float", maximum=1.0),
            "debug": FieldSpec("bool"),
            "count": FieldSpec("int"),
            "mode": FieldSpec("enum", choices=("fast",)),
            "secret": FieldSpec("str", required=True),
        }
        violations = validate_schema(resolve(layers, "prod"), schema)
        self.assertEqual(
            [(v.path, v.layer, v.code) for v in violations],
            [
                ("count", "base", "type"),
                ("debug", "base", "type"),
                ("mode", "base", "enum"),
                ("name", "base", "type"),
                ("port", "prod", "range"),
                ("ratio", "base", "range"),
                ("secret", None, "required"),
            ],
        )

    def test_below_minimum(self) -> None:
        violations = validate_schema(resolve([Layer("b", "base", {"n": 0})], "b"), {"n": FieldSpec("int", minimum=1)})
        self.assertEqual([v.code for v in violations], ["range"])
        self.assertIn("below minimum", violations[0].message)

    def test_invalid_specs(self) -> None:
        with self.assertRaises(ValueError):
            FieldSpec("list")
        with self.assertRaises(ValueError):
            FieldSpec("enum")
        with self.assertRaises(ValueError):
            FieldSpec("str", minimum=1)


class TestLinter(unittest.TestCase):
    def test_clean_config_has_no_findings(self) -> None:
        layers = stack(
            env_values={"db": {"password": "${DB_PASSWORD}"}, "debug": False},
            override_values={"db": {"port": 6432}},
        )
        resolved = resolve(layers, "override", {"DB_PASSWORD": "hunter2"})
        self.assertEqual(lint_config(resolved, {"db.host": FieldSpec("str", required=True)}), [])

    def test_secret_named_key_with_plaintext(self) -> None:
        layers = stack(env_values={"db": {"password": "hunter2"}, "auth": {"api-key": "abc", "token": ""}})
        findings = lint_config(resolve(layers, "override"))
        self.assertEqual(
            summary(findings),
            [
                ("secret_plaintext", "error", "auth.api-key", "production"),
                ("secret_plaintext", "error", "db.password", "production"),
            ],
        )

    def test_credential_shaped_value_under_any_key(self) -> None:
        aws_key = "AKIA" + "ABCD" * 4
        layers = stack(override_values={"db": {"host": aws_key}})
        findings = lint_config(resolve(layers, "override"))
        self.assertEqual(summary(findings), [("secret_plaintext", "error", "db.host", "override")])
        self.assertIn("credential", findings[0].message)

    def test_interpolated_secret_is_not_flagged(self) -> None:
        layers = stack(env_values={"db": {"password": "${DB_PASSWORD}"}})
        resolved = resolve(layers, "override", {"DB_PASSWORD": "hunter2"})
        self.assertEqual(lint_config(resolved), [])

    def test_production_debug_flags(self) -> None:
        layers = stack(
            env_values={"debug": True, "app": {"sql_debug": "on", "debug_mode": 0, "debugger": True}},
            override_values={"log": {"debug": "${DEBUG}"}},
        )
        resolved = resolve(layers, "override", {"DEBUG": "true"})
        self.assertEqual(
            summary(lint_config(resolved)),
            [
                ("production_debug", "error", "app.sql_debug", "production"),
                ("production_debug", "error", "debug", "production"),
                ("production_debug", "error", "log.debug", "override"),
                ("unused_override", "warning", "log.debug", "override"),
            ],
        )

    def test_debug_allowed_outside_production(self) -> None:
        layers = stack(env="staging", env_values={"debug": True})
        self.assertEqual(lint_config(resolve(layers, "override")), [])

    def test_custom_production_environment_names(self) -> None:
        layers = stack(env="live", env_values={"debug": True})
        findings = lint_config(resolve(layers, "override"), production_environments=["LIVE"])
        self.assertEqual(summary(findings), [("production_debug", "error", "debug", "live")])

    def test_missing_required_keys(self) -> None:
        schema = {
            "db.host": FieldSpec("str", required=True),
            "db.user": FieldSpec("str", required=True),
            "cache.url": FieldSpec("str", required=True),
            "cache.ttl": FieldSpec("int"),
        }
        findings = lint_config(resolve(stack(), "override"), schema)
        self.assertEqual(
            summary(findings),
            [
                ("missing_required", "error", "cache.url", None),
                ("missing_required", "error", "db.user", None),
            ],
        )

    def test_unused_override_keys(self) -> None:
        layers = stack(override_values={"db": {"port": 1, "prot": 2}, "cache": {"ttl": 30, "size": 5}})
        schema = {"cache.ttl": FieldSpec("int")}
        findings = lint_config(resolve(layers, "override"), schema)
        self.assertEqual(
            summary(findings),
            [
                ("unused_override", "warning", "cache.size", "override"),
                ("unused_override", "warning", "db.prot", "override"),
            ],
        )

    def test_environment_only_keys_are_not_unused(self) -> None:
        layers = stack(env_values={"extra": 1})
        self.assertEqual(lint_config(resolve(layers, "override")), [])

    def test_findings_are_sorted_and_deterministic(self) -> None:
        layers = stack(
            env_values={"zeta": {"secret": "hunter2"}, "debug": "yes"},
            override_values={"alpha": 1},
        )
        schema = {"beta": FieldSpec("str", required=True)}
        resolved = resolve(layers, "override")
        findings = lint_config(resolved, schema)
        self.assertEqual(
            summary(findings),
            [
                ("unused_override", "warning", "alpha", "override"),
                ("missing_required", "error", "beta", None),
                ("production_debug", "error", "debug", "production"),
                ("secret_plaintext", "error", "zeta.secret", "production"),
            ],
        )
        self.assertEqual(findings, lint_config(resolved, schema))


if __name__ == "__main__":
    unittest.main()
