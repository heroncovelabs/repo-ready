import unittest

from repo_ready.config_linter_l23_d04 import (
    ERROR,
    MISSING_REQUIRED,
    PRODUCTION_DEBUG,
    SECRET_PLAINTEXT,
    UNUSED_OVERRIDE,
    WARNING,
    Finding,
    lint_config,
)
from repo_ready.config_resolver_l23_d04 import (
    ConfigResolutionError,
    FieldSpec,
    InheritanceCycleError,
    SchemaViolation,
    UnresolvedVariableError,
    flatten,
    interpolate,
    resolve_config,
    validate_schema,
)


def _layers() -> dict:
    return {
        "base": {
            "app": {"name": "shop", "debug": False, "workers": 2},
            "db": {"host": "localhost", "port": 5432, "password": "${DB_PASSWORD}"},
            "features": ["a", "b"],
        },
        "production": {
            "extends": "base",
            "db": {"host": "db.internal"},
            "features": ["a"],
        },
        "override": {
            "extends": "production",
            "app": {"workers": 8},
        },
    }


class TestInheritance(unittest.TestCase):
    def test_chain_is_root_first(self) -> None:
        resolved = resolve_config(_layers(), "override")
        self.assertEqual(resolved.chain, ("base", "production", "override"))
        self.assertEqual(resolved.target, "override")

    def test_deep_merge(self) -> None:
        resolved = resolve_config(_layers(), "override")
        self.assertEqual(
            resolved.values,
            {
                "app": {"name": "shop", "debug": False, "workers": 8},
                "db": {"host": "db.internal", "port": 5432, "password": "${DB_PASSWORD}"},
                "features": ["a"],
            },
        )

    def test_layers_are_not_mutated(self) -> None:
        layers = _layers()
        resolve_config(layers, "override")
        self.assertEqual(layers, _layers())

    def test_provenance_tracks_last_writer(self) -> None:
        resolved = resolve_config(_layers(), "override")
        self.assertEqual(
            resolved.provenance,
            {
                "app.debug": "base",
                "app.name": "base",
                "app.workers": "override",
                "db.host": "production",
                "db.password": "base",
                "db.port": "base",
                "features": "production",
            },
        )
        self.assertEqual(list(resolved.provenance), sorted(resolved.provenance))

    def test_scalar_replacing_mapping_drops_nested_provenance(self) -> None:
        layers = {"base": {"db": {"host": "h", "port": 1}}, "env": {"extends": "base", "db": "sqlite://"}}
        resolved = resolve_config(layers, "env")
        self.assertEqual(resolved.values, {"db": "sqlite://"})
        self.assertEqual(resolved.provenance, {"db": "env"})

    def test_mapping_replacing_scalar(self) -> None:
        layers = {"base": {"db": "sqlite://"}, "env": {"extends": "base", "db": {"host": "h"}}}
        resolved = resolve_config(layers, "env")
        self.assertEqual(resolved.values, {"db": {"host": "h"}})
        self.assertEqual(resolved.provenance, {"db.host": "env"})

    def test_layer_paths(self) -> None:
        resolved = resolve_config(_layers(), "override")
        self.assertEqual(resolved.layer_paths["override"], frozenset({"app.workers"}))
        self.assertEqual(resolved.layer_paths["production"], frozenset({"db.host", "features"}))

    def test_two_layer_cycle(self) -> None:
        layers = {"a": {"extends": "b"}, "b": {"extends": "a"}}
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config(layers, "a")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))
        self.assertIn("a -> b -> a", str(ctx.exception))

    def test_self_cycle(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config({"a": {"extends": "a"}}, "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_cycle_reached_through_tail(self) -> None:
        layers = {"top": {"extends": "x"}, "x": {"extends": "y"}, "y": {"extends": "x"}}
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config(layers, "top")
        self.assertEqual(ctx.exception.cycle, ("x", "y", "x"))

    def test_cycle_is_resolution_error(self) -> None:
        self.assertTrue(issubclass(InheritanceCycleError, ConfigResolutionError))

    def test_unknown_parent(self) -> None:
        with self.assertRaisesRegex(ConfigResolutionError, "unknown layer: 'missing'"):
            resolve_config({"a": {"extends": "missing"}}, "a")

    def test_unknown_target(self) -> None:
        with self.assertRaises(ConfigResolutionError):
            resolve_config({}, "nope")

    def test_non_string_extends(self) -> None:
        with self.assertRaises(ConfigResolutionError):
            resolve_config({"a": {"extends": 3}}, "a")

    def test_dotted_key_rejected(self) -> None:
        with self.assertRaises(ConfigResolutionError):
            resolve_config({"a": {"db.host": "h"}}, "a")

    def test_flatten(self) -> None:
        self.assertEqual(flatten({"b": {"y": 1, "x": 2}, "a": 3}), {"a": 3, "b.x": 2, "b.y": 1})


class TestSchemaValidation(unittest.TestCase):
    def test_valid_values(self) -> None:
        schema = {
            "name": FieldSpec("str", required=True),
            "port": FieldSpec("int", minimum=1, maximum=65535),
            "ratio": FieldSpec("float", minimum=0, maximum=1),
            "debug": FieldSpec("bool"),
            "level": FieldSpec("enum", choices=("info", "warn")),
            "optional": FieldSpec("str"),
        }
        values = {"name": "x", "port": 80, "ratio": 1, "debug": False, "level": "info"}
        self.assertEqual(validate_schema(values, schema), [])

    def test_each_violation_code(self) -> None:
        schema = {
            "a.name": FieldSpec("str", required=True),
            "b.port": FieldSpec("int"),
            "c.debug": FieldSpec("bool"),
            "d.level": FieldSpec("enum", choices=("info",)),
            "e.low": FieldSpec("int", minimum=10),
            "f.high": FieldSpec("float", maximum=1.5),
        }
        values = {"b": {"port": "80"}, "c": {"debug": "yes"}, "d": {"level": "trace"}, "e": {"low": 5}, "f": {"high": 2.0}}
        violations = validate_schema(values, schema)
        self.assertEqual(
            [(v.path, v.code) for v in violations],
            [
                ("a.name", "required"),
                ("b.port", "type"),
                ("c.debug", "type"),
                ("d.level", "enum"),
                ("e.low", "range"),
                ("f.high", "range"),
            ],
        )
        self.assertIsInstance(violations[0], SchemaViolation)

    def test_bool_is_not_a_number(self) -> None:
        schema = {"n": FieldSpec("int"), "f": FieldSpec("float")}
        codes = [v.code for v in validate_schema({"n": True, "f": False}, schema)]
        self.assertEqual(codes, ["type", "type"])

    def test_float_is_not_int(self) -> None:
        self.assertEqual(validate_schema({"n": 1.5}, {"n": FieldSpec("int")})[0].code, "type")

    def test_mapping_in_the_way_counts_as_missing(self) -> None:
        violations = validate_schema({"db": "sqlite://"}, {"db.host": FieldSpec("str", required=True)})
        self.assertEqual([(v.path, v.code) for v in violations], [("db.host", "required")])

    def test_invalid_specs(self) -> None:
        with self.assertRaises(ValueError):
            FieldSpec("list")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FieldSpec("enum")


class TestInterpolation(unittest.TestCase):
    def test_substitutes_nested_and_list_values(self) -> None:
        values = {"db": {"url": "postgres://${HOST}:${PORT}/app", "port": 5432}, "hosts": ["${HOST}", 1]}
        result = interpolate(values, {"HOST": "db", "PORT": "5432"})
        self.assertEqual(result, {"db": {"url": "postgres://db:5432/app", "port": 5432}, "hosts": ["db", 1]})
        self.assertEqual(values["db"]["url"], "postgres://${HOST}:${PORT}/app")

    def test_missing_variables_fail_closed_with_all_paths(self) -> None:
        values = {"z": "${ZED}", "a": {"b": "${HOST}-${NOPE}"}, "items": ["${GONE}"]}
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate(values, {"HOST": "h"})
        self.assertEqual(ctx.exception.unresolved, (("a.b", "NOPE"), ("items[0]", "GONE"), ("z", "ZED")))
        self.assertIn("a.b: ${NOPE}", str(ctx.exception))

    def test_invalid_reference_name(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate({"a": "${}", "b": "${1BAD}"}, {"1BAD": "x"})
        self.assertEqual(ctx.exception.unresolved, (("a", ""), ("b", "1BAD")))

    def test_unterminated_reference(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate({"a": "${HOST"}, {"HOST": "h"})
        self.assertEqual(ctx.exception.unresolved, (("a", "<unterminated>"),))

    def test_plain_dollar_is_untouched(self) -> None:
        self.assertEqual(interpolate({"a": "cost $5"}, {}), {"a": "cost $5"})


class TestLinter(unittest.TestCase):
    def test_clean_config_has_no_findings(self) -> None:
        resolved = resolve_config(_layers(), "override")
        self.assertEqual(lint_config(resolved, "production"), [])

    def test_plaintext_secret_by_key_name(self) -> None:
        layers = _layers()
        layers["production"]["db"]["password"] = "hunter2"
        findings = lint_config(resolve_config(layers, "override"), "production")
        self.assertEqual(
            findings,
            [Finding("db.password", SECRET_PLAINTEXT, ERROR, "production", "secret-like value stored in plaintext")],
        )

    def test_plaintext_secret_by_value_shape(self) -> None:
        layers = {"base": {"aws": {"key_id": "AKIA" + "ABCD" * 4}, "tls": "-----BEGIN RSA " + "PRIVATE KEY-----\n..."}}
        findings = lint_config(resolve_config(layers, "base"), "dev")
        self.assertEqual([(f.path, f.rule, f.layer) for f in findings], [
            ("aws.key_id", SECRET_PLAINTEXT, "base"),
            ("tls", SECRET_PLAINTEXT, "base"),
        ])

    def test_secret_reference_and_empty_values_pass(self) -> None:
        layers = {"base": {"api_key": "${API_KEY}", "token": "", "secret_count": 3}}
        self.assertEqual(lint_config(resolve_config(layers, "base"), "production"), [])

    def test_partial_reference_secret_is_flagged(self) -> None:
        layers = {"base": {"auth_token": "prefix-${TOKEN}"}}
        findings = lint_config(resolve_config(layers, "base"), "dev")
        self.assertEqual([f.rule for f in findings], [SECRET_PLAINTEXT])

    def test_production_debug_flag(self) -> None:
        layers = _layers()
        layers["override"]["app"]["debug"] = True
        layers["production"]["log"] = {"sql_debug": "on"}
        findings = lint_config(resolve_config(layers, "override"), "Production")
        self.assertEqual(
            [(f.path, f.rule, f.severity, f.layer) for f in findings],
            [
                ("app.debug", PRODUCTION_DEBUG, ERROR, "override"),
                ("log.sql_debug", PRODUCTION_DEBUG, ERROR, "production"),
            ],
        )

    def test_debug_flag_allowed_outside_production(self) -> None:
        layers = _layers()
        layers["override"]["app"]["debug"] = True
        self.assertEqual(lint_config(resolve_config(layers, "override"), "staging"), [])

    def test_disabled_debug_flag_in_production(self) -> None:
        layers = {"base": {"debug": "false", "debug_port": 1}}
        self.assertEqual(lint_config(resolve_config(layers, "base"), "prod"), [])

    def test_missing_required_key(self) -> None:
        schema = {"db.user": FieldSpec("str", required=True), "db.host": FieldSpec("str", required=True)}
        findings = lint_config(resolve_config(_layers(), "override"), "production", schema)
        self.assertEqual(
            findings,
            [Finding("db.user", MISSING_REQUIRED, ERROR, None, "required key is missing")],
        )

    def test_unused_override_key(self) -> None:
        layers = _layers()
        layers["override"]["app"]["wrokers"] = 4
        layers["override"]["cache"] = {"ttl": 30}
        findings = lint_config(resolve_config(layers, "override"), "production")
        self.assertEqual(
            [(f.path, f.rule, f.severity, f.layer) for f in findings],
            [
                ("app.wrokers", UNUSED_OVERRIDE, WARNING, "override"),
                ("cache.ttl", UNUSED_OVERRIDE, WARNING, "override"),
            ],
        )

    def test_override_declared_in_schema_is_used(self) -> None:
        layers = _layers()
        layers["override"]["cache"] = {"ttl": 30}
        schema = {"cache.ttl": FieldSpec("int")}
        self.assertEqual(lint_config(resolve_config(layers, "override"), "production", schema), [])

    def test_override_replacing_subtree_is_used(self) -> None:
        layers = _layers()
        layers["override"]["db"] = "sqlite://"
        self.assertEqual(lint_config(resolve_config(layers, "override"), "production"), [])

    def test_single_layer_has_no_unused_overrides(self) -> None:
        self.assertEqual(lint_config(resolve_config({"base": {"x": 1}}, "base"), "dev"), [])

    def test_findings_are_sorted_errors_first(self) -> None:
        layers = _layers()
        layers["override"]["app"]["debug"] = True
        layers["override"]["aaa"] = 1
        layers["base"]["db"]["password"] = "hunter2"
        schema = {"zz.required": FieldSpec("str", required=True)}
        findings = lint_config(resolve_config(layers, "override"), "production", schema)
        self.assertEqual(
            [(f.severity, f.path, f.rule) for f in findings],
            [
                (ERROR, "app.debug", PRODUCTION_DEBUG),
                (ERROR, "db.password", SECRET_PLAINTEXT),
                (ERROR, "zz.required", MISSING_REQUIRED),
                (WARNING, "aaa", UNUSED_OVERRIDE),
            ],
        )
        self.assertEqual(findings, lint_config(resolve_config(layers, "override"), "production", schema))


if __name__ == "__main__":
    unittest.main()
