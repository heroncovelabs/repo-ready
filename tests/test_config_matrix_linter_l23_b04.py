import unittest

from repo_ready.config_linter_l23_b04 import (
    ERROR,
    MISSING_REQUIRED_KEY,
    PLAINTEXT_SECRET,
    PRODUCTION_DEBUG,
    SCHEMA_VIOLATION,
    UNUSED_OVERRIDE_KEY,
    WARNING,
    Finding,
    lint_config,
)
from repo_ready.config_resolver_l23_b04 import (
    OVERRIDE_LAYER,
    ConfigResolutionError,
    FieldSpec,
    InheritanceCycleError,
    Layer,
    SchemaViolation,
    UnresolvedVariableError,
    iter_leaves,
    resolve_chain,
    resolve_config,
    validate_schema,
)


def _layers() -> dict[str, Layer]:
    return {
        "base": Layer(
            {
                "app": {"name": "shop", "debug": False, "workers": 2},
                "database": {"host": "localhost", "port": 5432, "options": {"ssl": False}},
            }
        ),
        "staging": Layer({"database": {"host": "staging-db"}}, extends="base"),
        "production": Layer(
            {"app": {"workers": 8}, "database": {"options": {"ssl": True}}},
            extends="staging",
        ),
    }


class TestInheritance(unittest.TestCase):
    def test_chain_runs_from_root_to_environment(self) -> None:
        self.assertEqual(resolve_chain(_layers(), "production"), ("base", "staging", "production"))

    def test_deep_merge_keeps_sibling_keys(self) -> None:
        resolved = resolve_config(_layers(), "production")
        self.assertEqual(
            resolved.values,
            {
                "app": {"name": "shop", "debug": False, "workers": 8},
                "database": {"host": "staging-db", "port": 5432, "options": {"ssl": True}},
            },
        )

    def test_override_applies_last(self) -> None:
        resolved = resolve_config(_layers(), "production", override={"app": {"workers": 16}})
        self.assertEqual(resolved.values["app"]["workers"], 16)
        self.assertEqual(resolved.chain, ("base", "staging", "production", OVERRIDE_LAYER))

    def test_layers_are_not_mutated(self) -> None:
        layers = _layers()
        resolve_config(layers, "production", override={"database": {"port": 1}})
        self.assertEqual(layers["base"].values["database"]["port"], 5432)

    def test_self_cycle_is_detected(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain({"loop": Layer({}, extends="loop")}, "loop")
        self.assertEqual(ctx.exception.cycle, ("loop", "loop"))

    def test_indirect_cycle_names_the_loop(self) -> None:
        layers = {
            "prod": Layer({}, extends="a"),
            "a": Layer({}, extends="b"),
            "b": Layer({}, extends="a"),
        }
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config(layers, "prod")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))
        self.assertIn("a -> b -> a", str(ctx.exception))

    def test_unknown_parent_is_rejected(self) -> None:
        with self.assertRaises(ConfigResolutionError):
            resolve_chain({"dev": Layer({}, extends="missing")}, "dev")

    def test_reserved_override_name_is_rejected(self) -> None:
        with self.assertRaises(ConfigResolutionError):
            resolve_config({OVERRIDE_LAYER: Layer({})}, OVERRIDE_LAYER)

    def test_dotted_or_non_string_keys_are_rejected(self) -> None:
        for bad in ({"a.b": 1}, {1: "x"}, {"": 1}):
            with self.subTest(bad=bad), self.assertRaises(ConfigResolutionError):
                resolve_config({"base": Layer(bad)}, "base")


class TestProvenance(unittest.TestCase):
    def test_each_leaf_records_the_layer_that_set_it(self) -> None:
        resolved = resolve_config(_layers(), "production", override={"app": {"name": "x"}})
        self.assertEqual(
            resolved.provenance,
            {
                "app.name": OVERRIDE_LAYER,
                "app.debug": "base",
                "app.workers": "production",
                "database.host": "staging",
                "database.port": "base",
                "database.options.ssl": "production",
            },
        )

    def test_scalar_replacing_mapping_drops_nested_provenance(self) -> None:
        layers = {
            "base": Layer({"cache": {"host": "h", "port": 1}}),
            "dev": Layer({"cache": "disabled"}, extends="base"),
        }
        resolved = resolve_config(layers, "dev")
        self.assertEqual(resolved.values, {"cache": "disabled"})
        self.assertEqual(resolved.provenance, {"cache": "dev"})

    def test_mapping_replacing_scalar_drops_scalar_provenance(self) -> None:
        layers = {
            "base": Layer({"cache": "disabled"}),
            "dev": Layer({"cache": {"host": "h"}}, extends="base"),
        }
        resolved = resolve_config(layers, "dev")
        self.assertEqual(resolved.provenance, {"cache.host": "dev"})

    def test_inherited_and_override_paths(self) -> None:
        resolved = resolve_config(_layers(), "staging", override={"app": {"extra": 1}})
        self.assertIn("database.options", resolved.inherited_paths)
        self.assertIn("database.options.ssl", resolved.inherited_paths)
        self.assertNotIn("app.extra", resolved.inherited_paths)
        self.assertEqual(resolved.override_paths, frozenset({"app.extra"}))

    def test_iter_leaves_is_sorted(self) -> None:
        leaves = list(iter_leaves({"b": 1, "a": {"z": 2, "y": [3]}}))
        self.assertEqual(leaves, [("a.y", [3]), ("a.z", 2), ("b", 1)])


class TestInterpolation(unittest.TestCase):
    def test_variables_are_substituted(self) -> None:
        layers = {"base": Layer({"db": {"url": "pg://${HOST}:${PORT}/app", "hosts": ["${HOST}"]}})}
        resolved = resolve_config(layers, "base", variables={"HOST": "db", "PORT": "5432"})
        self.assertEqual(resolved.values["db"], {"url": "pg://db:5432/app", "hosts": ["db"]})
        self.assertEqual(resolved.raw["db"]["url"], "pg://${HOST}:${PORT}/app")

    def test_substitution_is_single_pass(self) -> None:
        layers = {"base": Layer({"a": "${X}"})}
        resolved = resolve_config(layers, "base", variables={"X": "${Y}"})
        self.assertEqual(resolved.values["a"], "${Y}")

    def test_unresolved_variables_fail_closed(self) -> None:
        layers = {
            "base": Layer({"db": {"password": "${DB_PASSWORD}"}}),
            "prod": Layer({"api": {"url": "${API}/${HOST}"}}, extends="base"),
        }
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve_config(layers, "prod", variables={"HOST": "h"})
        self.assertEqual(
            ctx.exception.unresolved,
            (("api.url", "prod", "API"), ("db.password", "base", "DB_PASSWORD")),
        )

    def test_unresolved_variable_inside_list_reports_leaf_path(self) -> None:
        layers = {"base": Layer({"hosts": ["ok", "${MISSING}"]})}
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve_config(layers, "base")
        self.assertEqual(ctx.exception.unresolved, (("hosts", "base", "MISSING"),))

    def test_malformed_reference_fails_closed(self) -> None:
        for raw in ("${UNCLOSED", "${1BAD}", "${}"):
            with self.subTest(raw=raw), self.assertRaises(UnresolvedVariableError) as ctx:
                resolve_config({"base": Layer({"a": raw})}, "base", variables={"UNCLOSED": "x"})
            self.assertEqual(ctx.exception.unresolved[0][:2], ("a", "base"))

    def test_override_values_are_interpolated_with_override_provenance(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve_config(_layers(), "base", override={"app": {"name": "${NAME}"}})
        self.assertEqual(ctx.exception.unresolved, (("app.name", OVERRIDE_LAYER, "NAME"),))


class TestSchema(unittest.TestCase):
    def test_valid_values_pass(self) -> None:
        schema = {
            "name": FieldSpec("str", required=True),
            "workers": FieldSpec("int", minimum=1, maximum=64),
            "ratio": FieldSpec("float", minimum=0, maximum=1),
            "debug": FieldSpec("bool"),
            "level": FieldSpec("enum", choices=("info", "warn")),
            "optional": FieldSpec("str"),
        }
        values = {"name": "x", "workers": 4, "ratio": 1, "debug": False, "level": "info"}
        self.assertEqual(validate_schema(values, schema), [])

    def test_violations_are_sorted_and_typed(self) -> None:
        schema = {
            "z.required": FieldSpec("str", required=True),
            "a.port": FieldSpec("int", minimum=1, maximum=65535),
            "b.ratio": FieldSpec("float", maximum=1.0),
            "c.flag": FieldSpec("bool"),
            "d.level": FieldSpec("enum", choices=("info",)),
            "e.count": FieldSpec("int"),
            "f.name": FieldSpec("str"),
        }
        values = {
            "a": {"port": 0},
            "b": {"ratio": 1.5},
            "c": {"flag": "yes"},
            "d": {"level": "debug"},
            "e": {"count": True},
            "f": {"name": 3},
        }
        violations = validate_schema(values, schema)
        self.assertEqual(
            [(v.path, v.code) for v in violations],
            [
                ("a.port", "range"),
                ("b.ratio", "range"),
                ("c.flag", "type"),
                ("d.level", "enum"),
                ("e.count", "type"),
                ("f.name", "type"),
                ("z.required", "missing"),
            ],
        )
        self.assertIsInstance(violations[0], SchemaViolation)

    def test_interpolated_values_are_not_coerced(self) -> None:
        layers = {"base": Layer({"port": "${PORT}"})}
        resolved = resolve_config(layers, "base", variables={"PORT": "80"})
        violations = validate_schema(resolved.values, {"port": FieldSpec("int")})
        self.assertEqual([v.code for v in violations], ["type"])

    def test_invalid_field_specs_are_rejected(self) -> None:
        for kwargs in (
            {"type": "list"},
            {"type": "enum"},
            {"type": "str", "choices": ("a",)},
            {"type": "str", "minimum": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FieldSpec(**kwargs)


class TestLinter(unittest.TestCase):
    def test_clean_config_has_no_findings(self) -> None:
        resolved = resolve_config(_layers(), "production")
        self.assertEqual(lint_config(resolved), [])

    def test_plaintext_secret_by_key_name(self) -> None:
        layers = {
            "base": Layer({"db": {"password": "hunter2", "api_token": "${TOKEN}", "secret": ""}}),
        }
        resolved = resolve_config(layers, "base", variables={"TOKEN": "hunter2"})
        findings = lint_config(resolved)
        self.assertEqual(len(findings), 1)
        finding = findings[0]
        self.assertEqual(
            (finding.path, finding.rule, finding.severity, finding.layer),
            ("db.password", PLAINTEXT_SECRET, ERROR, "base"),
        )
        self.assertNotIn("hunter2", finding.message)

    def test_plaintext_secret_by_value_pattern(self) -> None:
        access_key = "AKIA" + "ABCD" * 4
        pem = "-----BEGIN " + "RSA PRIVATE KEY-----\nabc"
        layers = {"base": Layer({"aws": {"id": access_key}, "tls": {"cert": pem}})}
        findings = lint_config(resolve_config(layers, "base"))
        self.assertEqual(
            [(f.path, f.rule, f.layer) for f in findings],
            [("aws.id", PLAINTEXT_SECRET, "base"), ("tls.cert", PLAINTEXT_SECRET, "base")],
        )
        self.assertTrue(all(access_key not in f.message for f in findings))

    def test_production_debug_flag(self) -> None:
        layers = _layers()
        layers["production"] = Layer({"app": {"debug": True, "flask_debug": "on"}}, extends="base")
        findings = lint_config(resolve_config(layers, "production"))
        self.assertEqual(
            [(f.path, f.rule, f.severity, f.layer) for f in findings],
            [
                ("app.debug", PRODUCTION_DEBUG, ERROR, "production"),
                ("app.flask_debug", PRODUCTION_DEBUG, ERROR, "production"),
            ],
        )

    def test_debug_flag_outside_production_is_allowed(self) -> None:
        layers = _layers()
        layers["staging"] = Layer({"app": {"debug": True}}, extends="base")
        self.assertEqual(lint_config(resolve_config(layers, "staging")), [])

    def test_production_debug_via_variable_and_custom_environments(self) -> None:
        layers = {"live": Layer({"debug_mode": "${DEBUG}", "debugger_port": 1})}
        resolved = resolve_config(layers, "live", variables={"DEBUG": "TRUE"})
        self.assertEqual(lint_config(resolved), [])
        findings = lint_config(resolved, production_environments={"live"})
        self.assertEqual([(f.path, f.rule) for f in findings], [("debug_mode", PRODUCTION_DEBUG)])

    def test_missing_required_key(self) -> None:
        schema = {"database.password": FieldSpec("str", required=True)}
        findings = lint_config(resolve_config(_layers(), "staging"), schema)
        self.assertEqual(
            findings,
            [
                Finding(
                    "database.password", MISSING_REQUIRED_KEY, ERROR, None, "required key is missing"
                )
            ],
        )

    def test_schema_violation_reports_layer(self) -> None:
        schema = {"app.workers": FieldSpec("int", maximum=4)}
        findings = lint_config(resolve_config(_layers(), "production"), schema)
        self.assertEqual(
            [(f.path, f.rule, f.severity, f.layer) for f in findings],
            [("app.workers", SCHEMA_VIOLATION, ERROR, "production")],
        )

    def test_unused_override_key(self) -> None:
        override = {
            "app": {"workers": 3, "wrokers": 4, "timeout": 5},
            "database": {"options": {"tls": True}},
        }
        schema = {"app.timeout": FieldSpec("int")}
        resolved = resolve_config(_layers(), "staging", override=override)
        findings = lint_config(resolved, schema)
        self.assertEqual(
            [(f.path, f.rule, f.severity, f.layer) for f in findings],
            [
                ("app.wrokers", UNUSED_OVERRIDE_KEY, WARNING, OVERRIDE_LAYER),
                ("database.options.tls", UNUSED_OVERRIDE_KEY, WARNING, OVERRIDE_LAYER),
            ],
        )

    def test_override_replacing_inherited_mapping_is_used(self) -> None:
        resolved = resolve_config(_layers(), "staging", override={"database": {"options": "none"}})
        self.assertEqual(lint_config(resolved), [])

    def test_findings_are_sorted_and_deterministic(self) -> None:
        layers = {
            "base": Layer({"z": {"token": "hunter2"}, "app": {"debug": True}}),
            "prod": Layer({"a": {"password": "hunter2"}}, extends="base"),
        }
        schema = {"m.required": FieldSpec("int", required=True)}
        resolved = resolve_config(layers, "prod", override={"b": {"unknown": 1}})
        findings = lint_config(resolved, schema)
        self.assertEqual(
            [(f.path, f.rule, f.layer) for f in findings],
            [
                ("a.password", PLAINTEXT_SECRET, "prod"),
                ("app.debug", PRODUCTION_DEBUG, "base"),
                ("b.unknown", UNUSED_OVERRIDE_KEY, OVERRIDE_LAYER),
                ("m.required", MISSING_REQUIRED_KEY, None),
                ("z.token", PLAINTEXT_SECRET, "base"),
            ],
        )
        self.assertEqual(findings, lint_config(resolved, schema))


if __name__ == "__main__":
    unittest.main()
