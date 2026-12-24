import unittest

from repo_ready.config_linter_l23_b04 import LintFinding, lint_config
from repo_ready.config_resolver_l23_b04 import (
    ConfigError,
    ConfigLayer,
    FieldSpec,
    InheritanceCycleError,
    InterpolationError,
    SchemaViolation,
    interpolate,
    merge_layers,
    resolve_chain,
    resolve_config,
    validate_schema,
)

# Credential-shaped literals are assembled from parts so no full token sits in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
PRIVATE_KEY_HEADER = "-----BEGIN RSA " + "PRIVATE KEY-----"
PASSWORD = "hunter2"


def matrix() -> list[ConfigLayer]:
    return [
        ConfigLayer("base", "base", {"app": {"name": "svc", "port": 8000, "debug": False}, "db": {"host": "localhost", "pool": 5}}),
        ConfigLayer("prod", "environment", {"app": {"port": 443}, "db": {"host": "db.internal"}}, extends="base"),
        ConfigLayer("prod-hotfix", "override", {"db": {"pool": 20}}, extends="prod"),
    ]


class TestInheritance(unittest.TestCase):
    def test_chain_is_root_first(self) -> None:
        self.assertEqual([layer.name for layer in resolve_chain(matrix(), "prod-hotfix")], ["base", "prod", "prod-hotfix"])

    def test_deep_merge_and_provenance(self) -> None:
        merged = merge_layers(matrix(), "prod-hotfix")
        self.assertEqual(merged.chain, ("base", "prod", "prod-hotfix"))
        self.assertEqual(
            merged.values,
            {"app": {"name": "svc", "port": 443, "debug": False}, "db": {"host": "db.internal", "pool": 20}},
        )
        self.assertEqual(
            merged.provenance,
            {"app.debug": "base", "app.name": "base", "app.port": "prod", "db.host": "prod", "db.pool": "prod-hotfix"},
        )
        self.assertEqual(list(merged.provenance), sorted(merged.provenance))

    def test_provenance_follows_type_replacement(self) -> None:
        layers = [
            ConfigLayer("base", "base", {"cache": {"ttl": 60, "size": 10}, "log": "info"}),
            ConfigLayer("dev", "environment", {"cache": "off", "log": {"level": "debug"}}, extends="base"),
        ]
        merged = merge_layers(layers, "dev")
        self.assertEqual(merged.values, {"cache": "off", "log": {"level": "debug"}})
        self.assertEqual(merged.provenance, {"cache": "dev", "log.level": "dev"})

    def test_lists_replace_rather_than_merge(self) -> None:
        layers = [
            ConfigLayer("base", "base", {"hosts": ["a", "b"]}),
            ConfigLayer("dev", "environment", {"hosts": ["c"]}, extends="base"),
        ]
        merged = merge_layers(layers, "dev")
        self.assertEqual(merged.values, {"hosts": ["c"]})
        self.assertEqual(merged.provenance, {"hosts": "dev"})

    def test_layers_are_not_mutated(self) -> None:
        layers = matrix()
        merge_layers(layers, "prod-hotfix")
        self.assertEqual(layers[0].data["db"], {"host": "localhost", "pool": 5})

    def test_cycle_is_detected_with_path(self) -> None:
        layers = [
            ConfigLayer("a", "environment", {}, extends="b"),
            ConfigLayer("b", "environment", {}, extends="c"),
            ConfigLayer("c", "environment", {}, extends="a"),
        ]
        with self.assertRaises(InheritanceCycleError) as ctx:
            merge_layers(layers, "a")
        self.assertEqual(ctx.exception.cycle, ["a", "b", "c", "a"])
        self.assertIn("a -> b -> c -> a", str(ctx.exception))

    def test_self_cycle_is_detected(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain([ConfigLayer("x", "base", {}, extends="x")], "x")
        self.assertEqual(ctx.exception.cycle, ["x", "x"])

    def test_cycle_reached_from_outside_reports_only_the_loop(self) -> None:
        layers = [
            ConfigLayer("top", "override", {}, extends="a"),
            ConfigLayer("a", "environment", {}, extends="b"),
            ConfigLayer("b", "environment", {}, extends="a"),
        ]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain(layers, "top")
        self.assertEqual(ctx.exception.cycle, ["a", "b", "a"])

    def test_unknown_and_duplicate_layers_fail(self) -> None:
        with self.assertRaisesRegex(ConfigError, "unknown layer 'missing'"):
            resolve_chain([ConfigLayer("dev", "environment", {}, extends="missing")], "dev")
        with self.assertRaisesRegex(ConfigError, "duplicate layer"):
            resolve_chain([ConfigLayer("a", "base", {}), ConfigLayer("a", "base", {})], "a")

    def test_kind_order_is_enforced(self) -> None:
        layers = [ConfigLayer("o", "override", {}), ConfigLayer("dev", "environment", {}, extends="o")]
        with self.assertRaisesRegex(ConfigError, "base -> environment -> override"):
            resolve_chain(layers, "dev")
        with self.assertRaisesRegex(ConfigError, "unknown kind"):
            ConfigLayer("x", "staging", {})

    def test_invalid_keys_are_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "invalid key 'a.b'"):
            merge_layers([ConfigLayer("base", "base", {"a.b": 1})], "base")


class TestInterpolation(unittest.TestCase):
    def test_variables_are_expanded(self) -> None:
        layers = [ConfigLayer("base", "base", {"db": {"url": "pg://${DB_HOST}:${DB_PORT}/app"}, "tags": ["${ENV}"], "n": 3})]
        resolved = resolve_config(layers, "base", {"DB_HOST": "h", "DB_PORT": "5432", "ENV": "prod"})
        self.assertEqual(resolved.values, {"db": {"url": "pg://h:5432/app"}, "tags": ["prod"], "n": 3})
        self.assertEqual(resolved.provenance, {"db.url": "base", "n": "base", "tags": "base"})

    def test_unresolved_variables_fail_closed(self) -> None:
        values = {"db": {"url": "${DB_URL}", "user": "${DB_USER}"}, "hosts": ["${HOST}"], "ok": "${SET}"}
        with self.assertRaises(InterpolationError) as ctx:
            interpolate(values, {"SET": "yes"})
        self.assertEqual(ctx.exception.unresolved, [("db.url", "DB_URL"), ("db.user", "DB_USER"), ("hosts[0]", "HOST")])
        self.assertIn("db.url: ${DB_URL}", str(ctx.exception))

    def test_resolve_without_variables_fails_on_references(self) -> None:
        layers = [ConfigLayer("base", "base", {"token": "${API_TOKEN}"})]
        with self.assertRaises(InterpolationError):
            resolve_config(layers, "base")


class TestSchemaValidation(unittest.TestCase):
    SCHEMA = {
        "app.name": FieldSpec("str", required=True),
        "app.port": FieldSpec("int", minimum=1, maximum=65535),
        "app.ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
        "app.debug": FieldSpec("bool"),
        "app.level": FieldSpec("enum", choices=("info", "warn")),
        "db.host": FieldSpec("str", required=True),
        "db.optional": FieldSpec("str"),
    }

    def test_valid_values_pass(self) -> None:
        values = {"app": {"name": "svc", "port": 80, "ratio": 1, "debug": True, "level": "info"}, "db": {"host": "h"}}
        self.assertEqual(validate_schema(values, self.SCHEMA), [])

    def test_violations_are_sorted_and_specific(self) -> None:
        values = {"app": {"name": 5, "port": 70000, "ratio": -0.5, "debug": "yes", "level": "trace"}}
        self.assertEqual(
            validate_schema(values, self.SCHEMA),
            [
                SchemaViolation("app.debug", "expected bool, got str"),
                SchemaViolation("app.level", "expected one of ['info', 'warn'], got 'trace'"),
                SchemaViolation("app.name", "expected str, got int"),
                SchemaViolation("app.port", "value 70000 is above maximum 65535"),
                SchemaViolation("app.ratio", "value -0.5 is below minimum 0.0"),
                SchemaViolation("db.host", "required key is missing"),
            ],
        )

    def test_bool_is_not_an_int(self) -> None:
        self.assertEqual(
            validate_schema({"n": True}, {"n": FieldSpec("int")}),
            [SchemaViolation("n", "expected int, got bool")],
        )

    def test_bad_specs_are_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            FieldSpec("list")
        with self.assertRaises(ConfigError):
            FieldSpec("enum")


class TestLinter(unittest.TestCase):
    def test_clean_config_has_no_findings(self) -> None:
        self.assertEqual(lint_config(matrix(), "prod-hotfix"), [])

    def test_secret_named_plaintext_is_flagged_with_provenance(self) -> None:
        layers = matrix()
        layers[1] = ConfigLayer("prod", "environment", {"db": {"password": PASSWORD, "api_token": "${TOKEN}"}}, extends="base")
        findings = lint_config(layers, "prod")
        self.assertEqual(
            findings,
            [LintFinding("error", "secret-plaintext", "db.password", "prod", "secret-like value stored in plaintext; use a ${VAR} reference")],
        )
        self.assertNotIn(PASSWORD, repr(findings))

    def test_secret_shapes_are_flagged_under_any_key(self) -> None:
        layers = [ConfigLayer("base", "base", {"aws": {"id": AWS_KEY}, "tls": {"pem": PRIVATE_KEY_HEADER}, "empty_secret": ""})]
        self.assertEqual(
            [(f.rule, f.path, f.layer) for f in lint_config(layers, "base")],
            [("secret-plaintext", "aws.id", "base"), ("secret-plaintext", "tls.pem", "base")],
        )

    def test_production_debug_is_flagged(self) -> None:
        layers = matrix()
        layers[2] = ConfigLayer("prod-hotfix", "override", {"app": {"debug": True}, "flask": {"DEBUG_MODE": "on"}}, extends="prod")
        findings = lint_config(layers, "prod-hotfix", schema={"flask.DEBUG_MODE": FieldSpec("str")})
        self.assertEqual(
            [(f.severity, f.rule, f.path, f.layer) for f in findings],
            [
                ("error", "production-debug", "app.debug", "prod-hotfix"),
                ("error", "production-debug", "flask.DEBUG_MODE", "prod-hotfix"),
            ],
        )

    def test_debug_outside_production_is_allowed(self) -> None:
        layers = [
            ConfigLayer("base", "base", {"debug": False}),
            ConfigLayer("dev", "environment", {"debug": True}, extends="base"),
        ]
        self.assertEqual(lint_config(layers, "dev"), [])
        self.assertEqual([f.rule for f in lint_config(layers, "dev", production_layers=frozenset({"dev"}))], ["production-debug"])

    def test_missing_required_keys_are_flagged(self) -> None:
        schema = {"app.name": FieldSpec("str", required=True), "auth.issuer": FieldSpec("str", required=True), "auth.aud": FieldSpec("str")}
        self.assertEqual(
            lint_config(matrix(), "prod-hotfix", schema=schema),
            [LintFinding("error", "missing-required", "auth.issuer", None, "required key is not set by any layer")],
        )

    def test_unused_override_keys_are_flagged(self) -> None:
        layers = matrix()
        layers[2] = ConfigLayer("prod-hotfix", "override", {"db": {"pool": 20, "pol": 30}, "feature": {"x": True}}, extends="prod")
        findings = lint_config(layers, "prod-hotfix", schema={"feature.x": FieldSpec("bool")})
        self.assertEqual(
            findings,
            [LintFinding("warning", "unused-override", "db.pol", "prod-hotfix", "override key does not override any inherited or declared key")],
        )

    def test_new_keys_in_environment_layers_are_not_unused_overrides(self) -> None:
        layers = matrix()
        layers[1] = ConfigLayer("prod", "environment", {"metrics": {"enabled": True}}, extends="base")
        self.assertEqual(lint_config(layers, "prod"), [])

    def test_findings_are_sorted_by_severity_path_and_rule(self) -> None:
        layers = [
            ConfigLayer("base", "base", {"z": {"secret": PASSWORD}, "debug": False}),
            ConfigLayer("production", "environment", {"debug": "true"}, extends="base"),
            ConfigLayer("hotfix", "override", {"a": {"extra": 1}, "b": {"password": PASSWORD}}, extends="production"),
        ]
        schema = {"m.required": FieldSpec("int", required=True)}
        findings = lint_config(layers, "hotfix", schema=schema)
        expected = [
            ("error", "secret-plaintext", "b.password", "hotfix"),
            ("error", "production-debug", "debug", "production"),
            ("error", "missing-required", "m.required", None),
            ("error", "secret-plaintext", "z.secret", "base"),
            ("warning", "unused-override", "a.extra", "hotfix"),
            ("warning", "unused-override", "b.password", "hotfix"),
        ]
        self.assertEqual([(f.severity, f.rule, f.path, f.layer) for f in findings], expected)
        self.assertEqual(findings, lint_config(list(reversed(layers)), "hotfix", schema=schema))

    def test_linter_propagates_cycles(self) -> None:
        with self.assertRaises(InheritanceCycleError):
            lint_config([ConfigLayer("a", "base", {}, extends="a")], "a")


if __name__ == "__main__":
    unittest.main()
