import unittest

from repo_ready.config_linter_l23_a04 import LintFinding, lint_config
from repo_ready.config_resolver_l23_a04 import (
    FieldSpec,
    InheritanceCycleError,
    SchemaViolation,
    UnknownLayerError,
    UnresolvedVariableError,
    flatten,
    interpolate,
    resolve_chain,
    resolve_layers,
    validate_schema,
)

LAYERS = {
    "base": {"app": {"name": "shop", "workers": 2}, "db": {"host": "localhost", "port": 5432}},
    "production": {"extends": "base", "app": {"workers": 8}, "db": {"host": "db.internal"}},
    "hotfix": {"extends": "production", "db": {"port": 6432}},
}


def summary(findings: list[LintFinding]) -> list[tuple[str, str, str, str | None]]:
    """Map findings to ``(rule, severity, path, layer)`` for compact assertions."""
    return [(f.rule, f.severity, f.path, f.layer) for f in findings]


class TestInheritance(unittest.TestCase):
    def test_chain_is_root_first(self) -> None:
        self.assertEqual(resolve_chain(LAYERS, "hotfix"), ("base", "production", "hotfix"))

    def test_deep_merge_base_environment_override(self) -> None:
        resolved = resolve_layers(LAYERS, "hotfix")
        self.assertEqual(
            resolved.values,
            {"app": {"name": "shop", "workers": 8}, "db": {"host": "db.internal", "port": 6432}},
        )
        self.assertEqual(resolved.chain, ("base", "production", "hotfix"))

    def test_provenance_records_layer_of_each_leaf(self) -> None:
        resolved = resolve_layers(LAYERS, "hotfix")
        self.assertEqual(
            resolved.provenance,
            {
                "app.name": "base",
                "app.workers": "production",
                "db.host": "production",
                "db.port": "hotfix",
            },
        )
        self.assertEqual(list(resolved.provenance), sorted(resolved.provenance))

    def test_scalar_replacing_subtree_drops_nested_provenance(self) -> None:
        layers = {
            "base": {"cache": {"host": "redis", "ttl": 60}},
            "dev": {"extends": "base", "cache": "disabled"},
        }
        resolved = resolve_layers(layers, "dev")
        self.assertEqual(resolved.values, {"cache": "disabled"})
        self.assertEqual(resolved.provenance, {"cache": "dev"})

    def test_mapping_replacing_scalar_and_lists_replace(self) -> None:
        layers = {
            "base": {"cache": "disabled", "hosts": ["a", "b"]},
            "dev": {"extends": "base", "cache": {"ttl": 5}, "hosts": ["c"]},
        }
        resolved = resolve_layers(layers, "dev")
        self.assertEqual(resolved.values, {"cache": {"ttl": 5}, "hosts": ["c"]})
        self.assertEqual(resolved.provenance, {"cache.ttl": "dev", "hosts": "dev"})

    def test_merge_does_not_mutate_layers(self) -> None:
        layers = {"base": {"hosts": ["a"]}, "dev": {"extends": "base"}}
        resolve_layers(layers, "dev").values["hosts"].append("b")
        self.assertEqual(layers["base"]["hosts"], ["a"])

    def test_two_layer_cycle_detected(self) -> None:
        layers = {"a": {"extends": "b"}, "b": {"extends": "a"}}
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_layers(layers, "a")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))

    def test_self_cycle_and_cycle_above_target(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain({"a": {"extends": "a"}}, "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))
        layers = {"top": {"extends": "x"}, "x": {"extends": "y"}, "y": {"extends": "x"}}
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain(layers, "top")
        self.assertEqual(ctx.exception.cycle, ("x", "y", "x"))
        self.assertIn("x -> y -> x", str(ctx.exception))

    def test_unknown_parent_rejected(self) -> None:
        with self.assertRaises(UnknownLayerError):
            resolve_layers({"dev": {"extends": "missing"}}, "dev")
        with self.assertRaises(UnknownLayerError):
            resolve_layers({}, "dev")

    def test_flatten_uses_dotted_paths(self) -> None:
        self.assertEqual(flatten({"a": {"b": {"c": 1}}, "d": [1]}), {"a.b.c": 1, "d": [1]})


class TestInterpolation(unittest.TestCase):
    def test_substitutes_nested_and_list_values(self) -> None:
        values = {"db": {"url": "pg://${HOST}:${PORT}/app"}, "hosts": ["${HOST}"], "n": 3}
        result = interpolate(values, {"HOST": "db", "PORT": "5432"})
        self.assertEqual(result, {"db": {"url": "pg://db:5432/app"}, "hosts": ["db"], "n": 3})
        self.assertEqual(values["db"]["url"], "pg://${HOST}:${PORT}/app")

    def test_unresolved_variables_fail_closed_with_all_paths(self) -> None:
        values = {"z": "${MISSING}", "a": {"b": "${HOST}-${OTHER}"}, "l": ["${GONE}"]}
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate(values, {"HOST": "db"})
        self.assertEqual(
            ctx.exception.missing, (("a.b", "OTHER"), ("l.0", "GONE"), ("z", "MISSING"))
        )
        self.assertIn("a.b: ${OTHER}", str(ctx.exception))

    def test_malformed_and_empty_references_fail(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate({"a": "${}", "b": "${not-valid}"}, {"not-valid": "x"})
        self.assertEqual(ctx.exception.missing, (("a", ""), ("b", "not-valid")))


class TestSchemaValidation(unittest.TestCase):
    SCHEMA = {
        "app.name": FieldSpec("str", required=True),
        "app.workers": FieldSpec("int", minimum=1, maximum=16),
        "app.ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
        "app.debug": FieldSpec("bool"),
        "app.mode": FieldSpec("enum", choices=("fast", "safe")),
        "db.password": FieldSpec("str", required=True),
    }

    def test_valid_values_pass(self) -> None:
        values = {
            "app": {"name": "shop", "workers": 4, "ratio": 1, "debug": False, "mode": "safe"},
            "db": {"password": "${DB_PASSWORD}"},
        }
        self.assertEqual(validate_schema(values, self.SCHEMA), [])

    def test_every_violation_kind_sorted_by_path(self) -> None:
        values = {"app": {"workers": 99, "ratio": "high", "debug": 1, "mode": "turbo"}}
        self.assertEqual(
            [(v.path, v.kind) for v in validate_schema(values, self.SCHEMA)],
            [
                ("app.debug", "type"),
                ("app.mode", "enum"),
                ("app.name", "required"),
                ("app.ratio", "type"),
                ("app.workers", "range"),
                ("db.password", "required"),
            ],
        )

    def test_bool_is_not_an_int_and_minimum_enforced(self) -> None:
        schema = {"n": FieldSpec("int", minimum=1)}
        self.assertEqual(validate_schema({"n": True}, schema)[0].kind, "type")
        self.assertEqual(
            validate_schema({"n": 0}, schema),
            [SchemaViolation("n", "range", "0 is below minimum 1")],
        )

    def test_invalid_specs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FieldSpec("list")
        with self.assertRaises(ValueError):
            FieldSpec("enum")


class TestLinterRules(unittest.TestCase):
    def test_clean_config_has_no_findings(self) -> None:
        layers = {
            "base": {"db": {"password": "${DB_PASSWORD}"}, "debug": True},
            "production": {"extends": "base", "debug": False},
        }
        self.assertEqual(lint_config(layers, "production"), [])

    def test_secret_like_key_with_plaintext_value(self) -> None:
        layers = {
            "base": {"db": {"password": "${DB_PASSWORD}", "user": "app"}},
            "dev": {"extends": "base", "db": {"password": "hunter2"}},
        }
        self.assertEqual(
            summary(lint_config(layers, "dev")),
            [("secret-plaintext", "error", "db.password", "dev")],
        )

    def test_secret_like_value_under_innocent_key(self) -> None:
        access_key = "AKIA" + "ABCD" * 4
        private_key = "-----BEGIN RSA " + "PRIVATE KEY-----\nabc"
        layers = {"base": {"notes": f"use {access_key}", "tls": {"pem": private_key}}}
        self.assertEqual(
            summary(lint_config(layers, "base")),
            [
                ("secret-plaintext", "error", "notes", "base"),
                ("secret-plaintext", "error", "tls.pem", "base"),
            ],
        )

    def test_production_debug_flags(self) -> None:
        layers = {
            "base": {"debug": False, "web": {"debug_toolbar": "off"}},
            "production": {"extends": "base", "debug": True, "web": {"debug_toolbar": "yes"}},
            "staging": {"extends": "base", "debug": True},
        }
        self.assertEqual(
            summary(lint_config(layers, "production")),
            [
                ("production-debug", "error", "debug", "production"),
                ("production-debug", "error", "web.debug_toolbar", "production"),
            ],
        )
        self.assertEqual(lint_config(layers, "staging"), [])

    def test_production_debug_inherited_through_override(self) -> None:
        layers = {
            "base": {"debug": 1},
            "Prod": {"extends": "base"},
            "hotfix": {"extends": "Prod"},
        }
        self.assertEqual(
            summary(lint_config(layers, "hotfix")),
            [("production-debug", "error", "debug", "base")],
        )
        self.assertEqual(lint_config(layers, "hotfix", production_layers=("live",)), [])

    def test_missing_required_keys(self) -> None:
        schema = {
            "db.host": FieldSpec("str", required=True),
            "db.name": FieldSpec("str", required=True),
            "db.pool": FieldSpec("int"),
        }
        self.assertEqual(
            summary(lint_config({"base": {"db": {"host": "x"}}}, "base", schema=schema)),
            [("missing-required", "error", "db.name", None)],
        )

    def test_unused_override_keys(self) -> None:
        layers = {
            "base": {"db": {"host": "localhost"}, "cache": {"ttl": 60}},
            "dev": {"extends": "base", "db": {"hots": "typo"}, "cache": "off", "extra": 1},
        }
        schema = {"extra": FieldSpec("int")}
        self.assertEqual(
            summary(lint_config(layers, "dev", schema=schema)),
            [("unused-override", "warning", "db.hots", "dev")],
        )

    def test_single_layer_has_no_unused_overrides(self) -> None:
        self.assertEqual(lint_config({"base": {"anything": 1}}, "base"), [])

    def test_findings_sorted_errors_first_then_path(self) -> None:
        layers = {
            "base": {"api": {"token": "${TOKEN}"}, "debug": False},
            "production": {"extends": "base", "zz_new": 1, "api": {"token": "hunter2"}},
            "override": {"extends": "production", "debug": True, "aa_new": 2},
        }
        schema = {"db.url": FieldSpec("str", required=True)}
        findings = lint_config(layers, "override", schema=schema)
        self.assertEqual(
            summary(findings),
            [
                ("secret-plaintext", "error", "api.token", "production"),
                ("missing-required", "error", "db.url", None),
                ("production-debug", "error", "debug", "override"),
                ("unused-override", "warning", "aa_new", "override"),
            ],
        )
        self.assertEqual(findings, lint_config(layers, "override", schema=schema))

    def test_cycle_propagates_from_linter(self) -> None:
        with self.assertRaises(InheritanceCycleError):
            lint_config({"a": {"extends": "b"}, "b": {"extends": "a"}}, "a")


if __name__ == "__main__":
    unittest.main()
