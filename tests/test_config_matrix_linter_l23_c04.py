import unittest

from repo_ready.config_linter_l23_c04 import LintFinding, lint_config
from repo_ready.config_resolver_l23_c04 import (
    ConfigCycleError,
    ConfigError,
    FieldSpec,
    InterpolationError,
    InterpolationIssue,
    Layer,
    SchemaIssue,
    interpolate,
    merge_layers,
    resolve,
    resolve_chain,
    validate_config,
)

# Credential-shaped literals are assembled from parts so no full token sits in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
PRIVATE_KEY_HEADER = "-----BEGIN RSA " + "PRIVATE KEY-----"
PASSWORD = "hunter2"


def layers(*items: Layer) -> dict[str, Layer]:
    return {layer.name: layer for layer in items}


BASE = Layer("base", {"app": {"name": "shop", "port": 8000, "debug": False}, "db": {"host": "localhost", "pool": {"size": 5, "timeout": 30}}})
PROD = Layer("prod", {"app": {"port": 443}, "db": {"host": "db.internal", "pool": {"size": 20}}}, parent="base")
HOTFIX = Layer("hotfix", {"db": {"pool": {"timeout": 60}}}, parent="prod")
STANDARD = layers(BASE, PROD, HOTFIX)


class TestInheritanceChain(unittest.TestCase):
    def test_chain_runs_root_first(self) -> None:
        self.assertEqual(resolve_chain(STANDARD, "hotfix"), ("base", "prod", "hotfix"))
        self.assertEqual(resolve_chain(STANDARD, "base"), ("base",))

    def test_self_cycle_is_rejected(self) -> None:
        with self.assertRaises(ConfigCycleError) as ctx:
            resolve_chain(layers(Layer("a", {}, parent="a")), "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_multi_layer_cycle_reports_loop(self) -> None:
        cyclic = layers(Layer("leaf", {}, parent="a"), Layer("a", {}, parent="b"), Layer("b", {}, parent="c"), Layer("c", {}, parent="a"))
        with self.assertRaises(ConfigCycleError) as ctx:
            merge_layers(cyclic, "leaf")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "c", "a"))
        self.assertIn("a -> b -> c -> a", str(ctx.exception))

    def test_unknown_parent_is_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "unknown layer 'missing' \\(parent of 'env'\\)"):
            resolve_chain(layers(Layer("env", {}, parent="missing")), "env")
        with self.assertRaisesRegex(ConfigError, "unknown layer 'nope'"):
            resolve_chain(STANDARD, "nope")

    def test_dotted_or_empty_keys_are_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "invalid key 'a.b'"):
            merge_layers(layers(Layer("base", {"x": {"a.b": 1}})), "base")
        with self.assertRaisesRegex(ConfigError, "invalid key ''"):
            merge_layers(layers(Layer("base", {"": 1})), "base")


class TestDeepMergeAndProvenance(unittest.TestCase):
    def test_deep_merge_values(self) -> None:
        config = merge_layers(STANDARD, "hotfix")
        self.assertEqual(
            config.values,
            {"app": {"name": "shop", "port": 443, "debug": False}, "db": {"host": "db.internal", "pool": {"size": 20, "timeout": 60}}},
        )

    def test_provenance_records_last_writer_of_each_leaf(self) -> None:
        config = merge_layers(STANDARD, "hotfix")
        self.assertEqual(
            config.provenance,
            {
                "app.debug": "base",
                "app.name": "base",
                "app.port": "prod",
                "db.host": "prod",
                "db.pool.size": "prod",
                "db.pool.timeout": "hotfix",
            },
        )
        self.assertEqual(list(config.provenance), sorted(config.provenance))

    def test_scalar_replacing_mapping_drops_nested_provenance(self) -> None:
        config = merge_layers(layers(BASE, Layer("env", {"db": "sqlite:///x"}, parent="base")), "env")
        self.assertEqual(config.values["db"], "sqlite:///x")
        self.assertEqual(config.provenance["db"], "env")
        self.assertNotIn("db.pool.size", config.provenance)

    def test_mapping_replacing_scalar_and_lists_replace_whole(self) -> None:
        base = Layer("base", {"cache": "off", "hosts": ["a", "b"]})
        env = Layer("env", {"cache": {"ttl": 10}, "hosts": ["c"]}, parent="base")
        config = merge_layers(layers(base, env), "env")
        self.assertEqual(config.values, {"cache": {"ttl": 10}, "hosts": ["c"]})
        self.assertEqual(config.provenance, {"cache.ttl": "env", "hosts": "env"})

    def test_layers_are_not_mutated(self) -> None:
        merge_layers(STANDARD, "hotfix")
        self.assertEqual(BASE.values["db"]["pool"], {"size": 5, "timeout": 30})


class TestInterpolation(unittest.TestCase):
    def test_expands_embedded_and_whole_references(self) -> None:
        base = Layer("base", {"url": "postgres://${DB_HOST}:${DB_PORT}/app", "port": "${DB_PORT}", "hosts": ["${DB_HOST}"]})
        config = resolve(layers(base), "base", {"DB_HOST": "db", "DB_PORT": 5432})
        self.assertEqual(config.values, {"url": "postgres://db:5432/app", "port": 5432, "hosts": ["db"]})
        self.assertEqual(config.provenance["url"], "base")

    def test_unresolved_variable_fails_closed(self) -> None:
        base = Layer("base", {"db": {"password": "${DB_PASSWORD}"}, "url": "x://${HOST}/${HOST}"})
        with self.assertRaises(InterpolationError) as ctx:
            resolve(layers(base), "base", {})
        self.assertEqual(
            ctx.exception.issues,
            [
                InterpolationIssue("db.password", "DB_PASSWORD", "unresolved"),
                InterpolationIssue("url", "HOST", "unresolved"),
                InterpolationIssue("url", "HOST", "unresolved"),
            ],
        )
        self.assertIn("db.password: unresolved ${DB_PASSWORD}", str(ctx.exception))

    def test_malformed_references_fail_closed(self) -> None:
        base = Layer("base", {"a": "${1BAD}", "b": "prefix ${OPEN", "c": ["${}"]})
        with self.assertRaises(InterpolationError) as ctx:
            interpolate(merge_layers(layers(base), "base"), {"OPEN": "x"})
        self.assertEqual(
            ctx.exception.issues,
            [
                InterpolationIssue("a", "1BAD", "invalid-name"),
                InterpolationIssue("b", "OPEN", "unterminated"),
                InterpolationIssue("c[0]", "", "invalid-name"),
            ],
        )

    def test_non_string_values_pass_through(self) -> None:
        config = resolve(STANDARD, "hotfix")
        self.assertEqual(config.values["db"]["pool"]["size"], 20)


class TestSchemaValidation(unittest.TestCase):
    def test_valid_config_has_no_issues(self) -> None:
        schema = {
            "app.name": FieldSpec("str", required=True),
            "app.port": FieldSpec("int", minimum=1, maximum=65535),
            "app.debug": FieldSpec("bool"),
            "db.pool.timeout": FieldSpec("float", minimum=0),
            "app.mode": FieldSpec("enum", choices=("fast", "safe")),
        }
        self.assertEqual(validate_config(merge_layers(STANDARD, "hotfix"), schema), [])

    def test_reports_type_enum_range_and_required(self) -> None:
        base = Layer("base", {"name": 3, "port": True, "ratio": "0.5", "flag": 1, "mode": "turbo", "workers": 0, "load": 1.5})
        schema = {
            "name": FieldSpec("str"),
            "port": FieldSpec("int"),
            "ratio": FieldSpec("float"),
            "flag": FieldSpec("bool"),
            "mode": FieldSpec("enum", choices=("fast", "safe")),
            "workers": FieldSpec("int", minimum=1),
            "load": FieldSpec("float", maximum=1.0),
            "region": FieldSpec("str", required=True),
            "zone": FieldSpec("str"),
        }
        issues = validate_config(merge_layers(layers(base), "base"), schema)
        self.assertEqual(
            [(issue.path, issue.code) for issue in issues],
            [
                ("flag", "type"),
                ("load", "range"),
                ("mode", "enum"),
                ("name", "type"),
                ("port", "type"),
                ("ratio", "type"),
                ("region", "missing-required"),
                ("workers", "range"),
            ],
        )
        self.assertEqual(issues[0], SchemaIssue("flag", "type", "expected bool, got int", "base"))
        self.assertIsNone(issues[6].layer)

    def test_invalid_specs_are_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            FieldSpec("list")
        with self.assertRaises(ConfigError):
            FieldSpec("enum")
        with self.assertRaises(ConfigError):
            FieldSpec("str", choices=("a",))
        with self.assertRaises(ConfigError):
            FieldSpec("str", minimum=1)


class TestLinter(unittest.TestCase):
    def test_clean_chain_has_no_findings(self) -> None:
        self.assertEqual(lint_config(STANDARD, "hotfix"), [])

    def test_secret_named_plaintext_value(self) -> None:
        base = Layer("base", {"db": {"password": PASSWORD, "api-key": "${API_KEY}", "token_ttl": 3600, "clientSecret": "<secret>"}})
        findings = lint_config(layers(base), "base")
        self.assertEqual(findings, [LintFinding("db.password", "secret-plaintext", "error", "base", findings[0].message)])
        self.assertNotIn(PASSWORD, findings[0].message)

    def test_secret_shaped_values_under_any_key(self) -> None:
        base = Layer("base", {"aws": {"id": AWS_KEY}, "tls": {"pem": PRIVATE_KEY_HEADER + "\nabc"}})
        findings = lint_config(layers(base), "base")
        self.assertEqual([(f.path, f.rule, f.layer) for f in findings], [("aws.id", "secret-plaintext", "base"), ("tls.pem", "secret-plaintext", "base")])

    def test_production_debug_flag(self) -> None:
        prod = Layer("prod", {"app": {"debug": "yes"}, "sql_debug": True, "debug_level": 0}, parent="base")
        findings = lint_config(layers(BASE, prod), "prod")
        self.assertEqual(
            [(f.path, f.rule, f.severity, f.layer) for f in findings],
            [
                ("app.debug", "production-debug", "error", "prod"),
                ("debug_level", "unused-override-key", "warning", "prod"),
                ("sql_debug", "production-debug", "error", "prod"),
                ("sql_debug", "unused-override-key", "warning", "prod"),
            ],
        )

    def test_debug_inherited_into_production_chain_is_flagged(self) -> None:
        dev_base = Layer("base", {"debug": 1})
        findings = lint_config(layers(dev_base, Layer("production", {}, parent="base")), "production")
        self.assertEqual(findings, [LintFinding("debug", "production-debug", "error", "base", findings[0].message)])

    def test_debug_outside_production_is_allowed(self) -> None:
        staging = Layer("staging", {"app": {"debug": True}}, parent="base")
        self.assertEqual(lint_config(layers(BASE, staging), "staging"), [])
        self.assertEqual(lint_config(layers(BASE, staging), "staging", production_layers=("staging",))[0].rule, "production-debug")

    def test_missing_required_key(self) -> None:
        schema = {"app.name": FieldSpec("str", required=True), "db.user": FieldSpec("str", required=True), "db.port": FieldSpec("int")}
        findings = lint_config(STANDARD, "hotfix", schema=schema)
        self.assertEqual(findings, [LintFinding("db.user", "missing-required-key", "error", None, "required key is not set by any layer")])

    def test_unused_override_key(self) -> None:
        env = Layer("env", {"db": {"hots": "typo", "pool": {"size": 9}}, "feature": {"beta": True}}, parent="base")
        override = Layer("override", {"db": {"hots": "again", "extra": 1}}, parent="env")
        findings = lint_config(layers(BASE, env, override), "override", schema={"feature.beta": FieldSpec("bool")})
        self.assertEqual(
            [(f.path, f.rule, f.severity, f.layer) for f in findings],
            [("db.extra", "unused-override-key", "warning", "override"), ("db.hots", "unused-override-key", "warning", "env")],
        )

    def test_findings_are_sorted_and_deterministic(self) -> None:
        base = Layer("base", {"z": {"token": PASSWORD}, "a": {"secret": PASSWORD}, "debug": "on"})
        prod = Layer("prod", {"m": {"password": PASSWORD}}, parent="base")
        schema = {"b.required": FieldSpec("str", required=True)}
        first = lint_config(layers(base, prod), "prod", schema=schema)
        second = lint_config(layers(prod, base), "prod", schema=schema)
        self.assertEqual(first, second)
        self.assertEqual(
            [(f.path, f.rule, f.layer) for f in first],
            [
                ("a.secret", "secret-plaintext", "base"),
                ("b.required", "missing-required-key", None),
                ("debug", "production-debug", "base"),
                ("m.password", "secret-plaintext", "prod"),
                ("m.password", "unused-override-key", "prod"),
                ("z.token", "secret-plaintext", "base"),
            ],
        )

    def test_cycle_propagates_from_linter(self) -> None:
        with self.assertRaises(ConfigCycleError):
            lint_config(layers(Layer("a", {}, parent="b"), Layer("b", {}, parent="a")), "a")


if __name__ == "__main__":
    unittest.main()
