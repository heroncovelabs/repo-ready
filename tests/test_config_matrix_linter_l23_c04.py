import unittest

from repo_ready.config_linter_l23_c04 import (
    ERROR,
    INVALID_VALUE,
    MISSING_REQUIRED_KEY,
    PRODUCTION_DEBUG,
    SECRET_PLAINTEXT,
    UNUSED_OVERRIDE_KEY,
    WARNING,
    LintFinding,
    lint_config,
)
from repo_ready.config_resolver_l23_c04 import (
    ConfigError,
    Field,
    InheritanceCycleError,
    Layer,
    UnresolvedVariableError,
    inheritance_chain,
    interpolate,
    merge_layers,
    resolve_config,
    validate_schema,
)

BASE = Layer("base", {"app": {"name": "svc", "debug": False}, "db": {"host": "localhost", "port": 5432}})
STAGING = Layer("staging", {"db": {"host": "staging-db"}}, parent="base")
PROD = Layer("prod", {"db": {"host": "prod-db", "pool": {"size": 20}}}, parent="base")
LAYERS = (BASE, STAGING, PROD)


class TestInheritanceChain(unittest.TestCase):
    def test_chain_runs_root_first(self) -> None:
        mid = Layer("mid", {}, parent="base")
        leaf = Layer("leaf", {}, parent="mid")
        self.assertEqual(inheritance_chain((BASE, mid, leaf), "leaf"), ("base", "mid", "leaf"))

    def test_self_cycle_is_detected(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            inheritance_chain((Layer("a", {}, parent="a"),), "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_multi_layer_cycle_reports_path(self) -> None:
        layers = (
            Layer("env", {}, parent="a"),
            Layer("a", {}, parent="b"),
            Layer("b", {}, parent="a"),
        )
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config(layers, "env")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))
        self.assertIn("a -> b -> a", str(ctx.exception))

    def test_unknown_parent_and_duplicates_are_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            inheritance_chain((Layer("env", {}, parent="missing"),), "env")
        with self.assertRaises(ConfigError):
            inheritance_chain((BASE, Layer("base", {})), "base")


class TestMergeAndProvenance(unittest.TestCase):
    def test_deep_merge_and_leaf_provenance(self) -> None:
        resolved = resolve_config(LAYERS, "prod")
        self.assertEqual(
            resolved.values,
            {
                "app": {"name": "svc", "debug": False},
                "db": {"host": "prod-db", "port": 5432, "pool": {"size": 20}},
            },
        )
        self.assertEqual(
            resolved.provenance,
            {
                "app.debug": "base",
                "app.name": "base",
                "db.host": "prod",
                "db.pool.size": "prod",
                "db.port": "base",
            },
        )
        self.assertEqual(resolved.chain, ("base", "prod"))

    def test_override_is_applied_last(self) -> None:
        override = Layer("override", {"db": {"port": 6432}})
        resolved = resolve_config(LAYERS, "staging", override=override)
        self.assertEqual(resolved.values["db"], {"host": "staging-db", "port": 6432})
        self.assertEqual(resolved.provenance["db.port"], "override")
        self.assertEqual(resolved.provenance["db.host"], "staging")
        self.assertEqual(resolved.chain, ("base", "staging", "override"))

    def test_scalar_replacing_mapping_drops_nested_provenance(self) -> None:
        merged = merge_layers((Layer("a", {"x": {"y": 1, "z": 2}}), Layer("b", {"x": "flat"})))
        self.assertEqual(merged.values, {"x": "flat"})
        self.assertEqual(merged.provenance, {"x": "b"})

    def test_mapping_replacing_scalar_and_lists_replace(self) -> None:
        merged = merge_layers(
            (Layer("a", {"x": 1, "hosts": ["a", "b"]}), Layer("b", {"x": {"y": 2}, "hosts": ["c"]}))
        )
        self.assertEqual(merged.values, {"x": {"y": 2}, "hosts": ["c"]})
        self.assertEqual(merged.provenance, {"hosts": "b", "x.y": "b"})

    def test_inputs_are_not_mutated(self) -> None:
        values = {"db": {"host": "h"}}
        merge_layers((Layer("a", values), Layer("b", {"db": {"port": 1}})))
        self.assertEqual(values, {"db": {"host": "h"}})

    def test_dotted_or_empty_keys_are_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            merge_layers((Layer("a", {"db.host": "h"}),))
        with self.assertRaises(ConfigError):
            merge_layers((Layer("a", {"db": {"": 1}}),))

    def test_override_must_not_collide_or_have_parent(self) -> None:
        with self.assertRaises(ConfigError):
            resolve_config(LAYERS, "prod", override=Layer("base", {}))
        with self.assertRaises(ConfigError):
            resolve_config(LAYERS, "prod", override=Layer("o", {}, parent="base"))


class TestInterpolation(unittest.TestCase):
    def test_variables_are_substituted(self) -> None:
        values = {"db": {"url": "pg://${HOST}:${PORT}/app"}, "tags": ["${HOST}"], "n": 3}
        result = interpolate(values, {"HOST": "h", "PORT": "5432"})
        self.assertEqual(result, {"db": {"url": "pg://h:5432/app"}, "tags": ["h"], "n": 3})

    def test_unresolved_variables_fail_closed_with_all_paths(self) -> None:
        values = {"b": "${MISSING}", "a": {"c": "x-${OTHER}"}, "list": ["${GONE}"]}
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate(values, {})
        self.assertEqual(
            ctx.exception.unresolved,
            (("a.c", "${OTHER}"), ("b", "${MISSING}"), ("list[0]", "${GONE}")),
        )

    def test_malformed_references_fail_closed(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate({"a": "${bad-name}", "b": "open ${HOST"}, {"HOST": "h"})
        self.assertEqual(ctx.exception.unresolved, (("a", "${bad-name}"), ("b", "${HOST")))

    def test_resolve_config_interpolates_and_keeps_raw(self) -> None:
        layers = (Layer("base", {"db": {"password": "${DB_PASSWORD}"}}),)
        resolved = resolve_config(layers, "base", variables={"DB_PASSWORD": "hunter2"})
        self.assertEqual(resolved.values, {"db": {"password": "hunter2"}})
        self.assertEqual(resolved.raw, {"db": {"password": "${DB_PASSWORD}"}})
        with self.assertRaises(UnresolvedVariableError):
            resolve_config(layers, "base")


class TestSchemaValidation(unittest.TestCase):
    SCHEMA = {
        "name": Field("str", required=True),
        "port": Field("int", minimum=1, maximum=65535),
        "ratio": Field("float", minimum=0.0, maximum=1.0),
        "debug": Field("bool"),
        "level": Field("enum", choices=("info", "warn")),
        "region": Field("str", required=True),
        "optional": Field("str"),
    }

    def test_valid_values_pass(self) -> None:
        values = {"name": "svc", "port": 80, "ratio": 1, "debug": True, "level": "info", "region": "eu"}
        self.assertEqual(validate_schema(values, self.SCHEMA), ())

    def test_violations_are_sorted_and_typed(self) -> None:
        values = {"name": 5, "port": 70000, "ratio": -0.5, "debug": "yes", "level": "trace"}
        violations = validate_schema(values, self.SCHEMA)
        self.assertEqual(
            [(v.path, v.kind) for v in violations],
            [
                ("debug", "type"),
                ("level", "enum"),
                ("name", "type"),
                ("port", "range"),
                ("ratio", "range"),
                ("region", "missing"),
            ],
        )

    def test_bool_is_not_an_int_or_float(self) -> None:
        schema = {"a": Field("int"), "b": Field("float")}
        violations = validate_schema({"a": True, "b": False}, schema)
        self.assertEqual([(v.path, v.kind) for v in violations], [("a", "type"), ("b", "type")])

    def test_nested_paths_are_looked_up(self) -> None:
        schema = {"db.port": Field("int", required=True)}
        self.assertEqual(validate_schema({"db": {"port": 1}}, schema), ())
        self.assertEqual(validate_schema({"db": {}}, schema)[0].kind, "missing")

    def test_invalid_field_declarations_are_rejected(self) -> None:
        for kwargs in (
            {"type": "list"},
            {"type": "enum"},
            {"type": "str", "choices": ("a",)},
            {"type": "str", "minimum": 1},
            {"type": "int", "minimum": 5, "maximum": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ConfigError):
                Field(**kwargs)


class TestLinter(unittest.TestCase):
    def test_clean_config_has_no_findings(self) -> None:
        layers = (Layer("base", {"db": {"password": "${DB_PASSWORD}"}, "debug": False}),)
        self.assertEqual(lint_config(layers, "base", variables={"DB_PASSWORD": "hunter2"}), ())

    def test_secret_plaintext_by_key_name(self) -> None:
        layers = (
            BASE,
            Layer("staging", {"db": {"password": "hunter2"}, "api_token": "abc"}, parent="base"),
        )
        findings = lint_config(layers, "staging")
        self.assertEqual(
            findings,
            (
                LintFinding("api_token", SECRET_PLAINTEXT, ERROR, "staging", "secret-like value stored in plaintext"),
                LintFinding("db.password", SECRET_PLAINTEXT, ERROR, "staging", "secret-like value stored in plaintext"),
            ),
        )

    def test_secret_plaintext_by_value_pattern(self) -> None:
        access_key = "AKIA" + "ABCD" * 4
        layers = (Layer("base", {"cloud": {"id": access_key}}),)
        findings = lint_config(layers, "base")
        self.assertEqual([(f.path, f.rule, f.layer) for f in findings], [("cloud.id", SECRET_PLAINTEXT, "base")])

    def test_secret_references_and_empty_values_are_allowed(self) -> None:
        layers = (Layer("base", {"password": "${PW}", "token": "", "secret_count": 3}),)
        self.assertEqual(lint_config(layers, "base", variables={"PW": "hunter2"}), ())

    def test_production_debug_flag(self) -> None:
        layers = (*LAYERS, Layer("debugprod", {"app": {"debug": True}}, parent="prod"))
        findings = lint_config(layers, "debugprod", production_environments={"debugprod"})
        self.assertEqual(
            findings,
            (LintFinding("app.debug", PRODUCTION_DEBUG, ERROR, "debugprod", "debug flag enabled in 'debugprod'"),),
        )

    def test_production_debug_uses_interpolated_value_and_override_provenance(self) -> None:
        override = Layer("hotfix", {"app": {"debug_mode": "${DEBUG}"}})
        findings = lint_config(LAYERS, "prod", override=override, variables={"DEBUG": "true"})
        self.assertEqual(
            [(f.path, f.rule, f.layer) for f in findings],
            [("app.debug_mode", PRODUCTION_DEBUG, "hotfix"), ("app.debug_mode", UNUSED_OVERRIDE_KEY, "hotfix")],
        )

    def test_debug_outside_production_is_allowed(self) -> None:
        layers = (Layer("base", {"debug": True}),)
        self.assertEqual(lint_config(layers, "base"), ())

    def test_missing_required_and_invalid_values(self) -> None:
        schema = {"db.port": Field("int", maximum=1024), "db.user": Field("str", required=True)}
        findings = lint_config(LAYERS, "staging", schema=schema)
        self.assertEqual(
            [(f.path, f.rule, f.severity, f.layer) for f in findings],
            [
                ("db.port", INVALID_VALUE, ERROR, "base"),
                ("db.user", MISSING_REQUIRED_KEY, ERROR, None),
            ],
        )

    def test_unused_override_keys(self) -> None:
        override = Layer("override", {"db": {"port": 1, "prot": 2}, "extra": {"flag": "x"}})
        findings = lint_config(LAYERS, "staging", override=override)
        self.assertEqual(
            findings,
            (
                LintFinding("db.prot", UNUSED_OVERRIDE_KEY, WARNING, "override", "override key is not defined by any inherited layer"),
                LintFinding("extra.flag", UNUSED_OVERRIDE_KEY, WARNING, "override", "override key is not defined by any inherited layer"),
            ),
        )

    def test_override_key_defined_only_by_another_environment_is_unused(self) -> None:
        override = Layer("override", {"db": {"pool": {"size": 5}}})
        findings = lint_config(LAYERS, "staging", override=override)
        self.assertEqual([(f.path, f.rule) for f in findings], [("db.pool.size", UNUSED_OVERRIDE_KEY)])
        self.assertEqual(lint_config(LAYERS, "prod", override=override), ())

    def test_findings_are_deterministic_and_sorted(self) -> None:
        schema = {"a.required": Field("str", required=True)}
        layers = (
            Layer("base", {"z": {"password": "hunter2"}, "debug": "on"}),
            Layer("prod", {"m": {"token": "t"}}, parent="base"),
        )
        override = Layer("override", {"b": {"new": 1}})
        first = lint_config(layers, "prod", override=override, schema=schema)
        second = lint_config(tuple(reversed(layers)), "prod", override=override, schema=schema)
        self.assertEqual(first, second)
        self.assertEqual(
            [(f.path, f.rule) for f in first],
            [
                ("a.required", MISSING_REQUIRED_KEY),
                ("b.new", UNUSED_OVERRIDE_KEY),
                ("debug", PRODUCTION_DEBUG),
                ("m.token", SECRET_PLAINTEXT),
                ("z.password", SECRET_PLAINTEXT),
            ],
        )

    def test_linter_fails_closed_on_cycles_and_unresolved_variables(self) -> None:
        with self.assertRaises(InheritanceCycleError):
            lint_config((Layer("a", {}, parent="b"), Layer("b", {}, parent="a")), "a")
        with self.assertRaises(UnresolvedVariableError):
            lint_config((Layer("base", {"url": "${URL}"}),), "base")


if __name__ == "__main__":
    unittest.main()
