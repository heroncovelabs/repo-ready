"""Tests for the configuration inheritance resolver and policy linter."""

from __future__ import annotations

import pytest

from repo_ready.config_linter_l23_d04 import Finding, lint
from repo_ready.config_resolver_l23_d04 import (
    ConfigLayer,
    ConfigError,
    FieldSpec,
    InheritanceCycleError,
    InterpolationError,
    LayerError,
    SchemaError,
    SchemaIssue,
    SchemaValidationError,
    UnresolvedVariableError,
    resolve,
    validate_values,
)


def _base() -> ConfigLayer:
    return ConfigLayer(
        "base",
        {"db": {"host": "localhost", "port": 5432, "password": "${DB_PASS}"}, "debug": False, "log": {"level": "info"}},
    )


def _prod() -> ConfigLayer:
    return ConfigLayer("prod", {"db": {"host": "db.prod"}, "log": {"level": "warn"}}, parent="base")


# ---------------------------------------------------------------- inheritance


def test_chain_is_root_first_and_deep_merged() -> None:
    resolved = resolve([_base(), _prod()], "prod", {"DB_PASS": "s3cret-value"})
    assert resolved.chain == ("base", "prod")
    assert resolved.values == {
        "db": {"host": "db.prod", "port": 5432, "password": "s3cret-value"},
        "debug": False,
        "log": {"level": "warn"},
    }


def test_root_environment_resolves_its_own_layer_only() -> None:
    resolved = resolve([_base(), _prod()], "base", {"DB_PASS": "x"})
    assert resolved.chain == ("base",)
    assert resolved.get("db.host") == "localhost"


def test_get_returns_default_for_absent_path() -> None:
    resolved = resolve([_base()], "base", {"DB_PASS": "x"})
    assert resolved.get("db.missing", "fallback") == "fallback"
    assert resolved.get("db.port") == 5432


def test_scalar_overrides_mapping_and_mapping_overrides_scalar() -> None:
    root = ConfigLayer("root", {"cache": {"ttl": 60}, "mode": "simple"})
    child = ConfigLayer("child", {"cache": "disabled", "mode": {"name": "fancy"}}, parent="root")
    resolved = resolve([root, child], "child")
    assert resolved.values == {"cache": "disabled", "mode": {"name": "fancy"}}


def test_inputs_are_not_mutated() -> None:
    values = {"db": {"host": "a"}}
    layer = ConfigLayer("base", values)
    resolve([layer], "base")
    assert values == {"db": {"host": "a"}}


# ---------------------------------------------------------------- provenance


def test_provenance_names_layer_that_set_each_leaf() -> None:
    resolved = resolve([_base(), _prod()], "prod", {"DB_PASS": "x"})
    assert resolved.provenance == {
        "db.host": "prod",
        "db.password": "base",
        "db.port": "base",
        "debug": "base",
        "log.level": "prod",
    }


def test_provenance_is_sorted_by_path() -> None:
    resolved = resolve([_base(), _prod()], "prod", {"DB_PASS": "x"})
    assert list(resolved.provenance) == sorted(resolved.provenance)


def test_provenance_tracks_replacement_of_subtree() -> None:
    root = ConfigLayer("root", {"cache": {"ttl": 60, "size": 3}})
    child = ConfigLayer("child", {"cache": "off"}, parent="root")
    resolved = resolve([root, child], "child")
    assert resolved.provenance == {"cache": "child"}


def test_references_record_variables_used_per_path() -> None:
    resolved = resolve([_base(), _prod()], "prod", {"DB_PASS": "x"})
    assert resolved.references == {"db.password": ("DB_PASS",)}


# ---------------------------------------------------------------- cycles and layers


def test_three_layer_cycle_is_reported_with_path() -> None:
    a = ConfigLayer("a", {}, parent="b")
    b = ConfigLayer("b", {}, parent="c")
    c = ConfigLayer("c", {}, parent="a")
    with pytest.raises(InheritanceCycleError, match="a -> b -> c -> a"):
        resolve([a, b, c], "a")


def test_cycle_not_reachable_from_environment_is_ignored() -> None:
    root = ConfigLayer("root", {"k": 1})
    loop_a = ConfigLayer("loop_a", {}, parent="loop_b")
    loop_b = ConfigLayer("loop_b", {}, parent="loop_a")
    resolved = resolve([root, loop_a, loop_b], "root")
    assert resolved.values == {"k": 1}


def test_self_parent_is_rejected_on_construction() -> None:
    with pytest.raises(InheritanceCycleError):
        ConfigLayer("a", {}, parent="a")


def test_unknown_parent_raises_layer_error() -> None:
    with pytest.raises(LayerError, match="unknown layer 'ghost'"):
        resolve([ConfigLayer("a", {}, parent="ghost")], "a")


def test_unknown_environment_raises_layer_error() -> None:
    with pytest.raises(LayerError, match="unknown layer 'staging'"):
        resolve([_base()], "staging")


def test_duplicate_layer_names_raise() -> None:
    with pytest.raises(LayerError, match="duplicate layer 'base'"):
        resolve([_base(), _base()], "base")


@pytest.mark.parametrize("name", ["", None, 3])
def test_invalid_layer_name_rejected(name: object) -> None:
    with pytest.raises(LayerError):
        ConfigLayer(name, {})  # type: ignore[arg-type]


def test_non_mapping_layer_values_rejected() -> None:
    with pytest.raises(LayerError):
        ConfigLayer("a", ["not", "a", "mapping"])  # type: ignore[arg-type]


@pytest.mark.parametrize("environment", ["", None])
def test_empty_environment_rejected(environment: object) -> None:
    with pytest.raises(LayerError):
        resolve([_base()], environment)  # type: ignore[arg-type]


def test_dotted_key_rejected() -> None:
    with pytest.raises(ConfigError, match="invalid key"):
        resolve([ConfigLayer("a", {"a.b": 1})], "a")


# ---------------------------------------------------------------- interpolation


def test_unresolved_variable_fails_closed_with_location() -> None:
    with pytest.raises(UnresolvedVariableError) as info:
        resolve([_base()], "base", {})
    assert info.value.path == "db.password"
    assert info.value.names == ("DB_PASS",)


def test_unresolved_variable_error_lists_all_missing_names_sorted() -> None:
    layer = ConfigLayer("a", {"url": "${HOST}:${PORT}/${HOST}"})
    with pytest.raises(UnresolvedVariableError) as info:
        resolve([layer], "a", {"PORT": "1"})
    assert info.value.names == ("HOST",)


def test_multiple_variables_in_one_value_are_substituted() -> None:
    layer = ConfigLayer("a", {"url": "http://${HOST}:${PORT}/x"})
    resolved = resolve([layer], "a", {"HOST": "h", "PORT": "8080"})
    assert resolved.values == {"url": "http://h:8080/x"}
    assert resolved.references == {"url": ("HOST", "PORT")}


def test_value_without_variables_has_no_reference_entry() -> None:
    resolved = resolve([_base()], "base", {"DB_PASS": "x"})
    assert "db.host" not in resolved.references


@pytest.mark.parametrize("bad", ["${DB PASS}", "${1ABC}", "${}", "${UNCLOSED"])
def test_malformed_variable_reference_rejected(bad: str) -> None:
    layer = ConfigLayer("a", {"k": bad})
    with pytest.raises(InterpolationError):
        resolve([layer], "a", {"A": "1"})


def test_interpolation_errors_are_config_errors() -> None:
    assert issubclass(UnresolvedVariableError, InterpolationError)
    assert issubclass(InterpolationError, ConfigError)


# ---------------------------------------------------------------- schema


def _schema() -> dict[str, FieldSpec]:
    return {
        "db.port": FieldSpec("int", required=True, minimum=1, maximum=65535),
        "debug": FieldSpec("bool"),
        "log.level": FieldSpec("enum", choices=("debug", "info", "warn")),
        "missing.key": FieldSpec("str", required=True),
    }


def test_validate_values_reports_every_issue_sorted() -> None:
    values = {"db": {"port": 70000}, "debug": "yes", "log": {"level": "trace"}}
    issues = validate_values(values, _schema())
    assert [issue.path for issue in issues] == ["db.port", "debug", "log.level", "missing.key"]
    assert [issue.code for issue in issues] == ["range", "type", "choice", "missing"]
    assert all(isinstance(issue, SchemaIssue) for issue in issues)


def test_validate_values_accepts_valid_values() -> None:
    values = {"db": {"port": 5432}, "debug": True, "log": {"level": "info"}, "missing": {"key": "x"}}
    assert validate_values(values, _schema()) == ()


def test_optional_absent_key_is_not_reported() -> None:
    issues = validate_values({"db": {"port": 1}, "missing": {"key": "x"}}, _schema())
    assert issues == ()


def test_bool_is_not_an_int_and_int_is_not_a_bool() -> None:
    schema = {"n": FieldSpec("int"), "b": FieldSpec("bool")}
    issues = validate_values({"n": True, "b": 1}, schema)
    assert [issue.code for issue in issues] == ["type", "type"]


def test_float_accepts_int_values() -> None:
    assert validate_values({"ratio": 2}, {"ratio": FieldSpec("float")}) == ()


def test_range_boundaries_are_inclusive() -> None:
    schema = {"port": FieldSpec("int", minimum=1, maximum=10)}
    assert validate_values({"port": 1}, schema) == ()
    assert validate_values({"port": 10}, schema) == ()
    assert [i.code for i in validate_values({"port": 0}, schema)] == ["range"]
    assert [i.code for i in validate_values({"port": 11}, schema)] == ["range"]


def test_resolve_raises_schema_validation_error() -> None:
    with pytest.raises(SchemaValidationError) as info:
        resolve([_base()], "base", {"DB_PASS": "x"}, {"db.port": FieldSpec("str")})
    assert [issue.path for issue in info.value.issues] == ["db.port"]


def test_resolve_passes_when_schema_satisfied() -> None:
    resolved = resolve([_base()], "base", {"DB_PASS": "x"}, {"db.port": FieldSpec("int", minimum=1)})
    assert resolved.get("db.port") == 5432


@pytest.mark.parametrize(
    "kwargs",
    [
        {"type": "decimal"},
        {"type": "enum"},
        {"type": "str", "choices": ("a",)},
        {"type": "str", "minimum": 1},
        {"type": "int", "minimum": 5, "maximum": 1},
        {"type": "int", "minimum": True},
    ],
)
def test_invalid_field_spec_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(SchemaError):
        FieldSpec(**kwargs)  # type: ignore[arg-type]


def test_schema_entry_must_be_field_spec() -> None:
    with pytest.raises(SchemaError):
        resolve([_base()], "base", {"DB_PASS": "x"}, {"db.port": "int"})  # type: ignore[dict-item]


# ---------------------------------------------------------------- linter


def _lint_fixture() -> tuple[ConfigLayer, ConfigLayer]:
    base = ConfigLayer(
        "base",
        {"db": {"host": "db", "password": "hunter2"}, "api": {"token": "${API_TOKEN}"}, "debug": False},
    )
    prod = ConfigLayer("prod", {"debug": True}, parent="base")
    return base, prod


def test_lint_reports_every_rule_with_exact_paths_and_provenance() -> None:
    base, prod = _lint_fixture()
    resolved = resolve([base, prod], "prod", {"API_TOKEN": "realtoken987"})
    findings = lint(resolved, required=("db.name", "db.host"), override_keys=("log.format", "debug"))
    assert findings == (
        Finding("db.name", "missing-required", "high", "required key is missing", None),
        Finding("db.password", "secret-plaintext", "high", "secret-like key holds a plaintext value", "base"),
        Finding("debug", "production-debug", "high", "debug enabled in a production environment", "prod"),
        Finding("log.format", "unused-override", "low", "override key is not present in the resolved configuration", None),
    )


def test_lint_is_deterministic() -> None:
    base, prod = _lint_fixture()
    resolved = resolve([base, prod], "prod", {"API_TOKEN": "realtoken987"})
    assert lint(resolved, required=("z.k", "a.k")) == lint(resolved, required=("a.k", "z.k"))


def test_debug_in_non_production_environment_is_not_flagged() -> None:
    base, _ = _lint_fixture()
    dev = ConfigLayer("dev", {"debug": True}, parent="base")
    resolved = resolve([base, dev], "dev", {"DB_PASS": "x", "API_TOKEN": "v"})
    assert not [f for f in lint(resolved) if f.rule == "production-debug"]


def test_production_debug_uses_configured_environments() -> None:
    resolved = resolve([ConfigLayer("live", {"debug": True})], "live")
    assert [f.rule for f in lint(resolved, production_environments=("live",))] == ["production-debug"]
    assert lint(resolved, production_environments=()) == ()


def test_placeholder_and_variable_secrets_are_not_flagged() -> None:
    layer = ConfigLayer(
        "base",
        {"db": {"password": "changeme"}, "api": {"token": "${API_TOKEN}"}, "smtp": {"secret": "xxxx"}},
    )
    resolved = resolve([layer], "base", {"API_TOKEN": "abc"})
    assert lint(resolved) == ()


def test_secret_rule_ignores_non_secret_keys_and_non_strings() -> None:
    layer = ConfigLayer("base", {"name": "plain", "api": {"token_ttl": 3600}, "password_policy": {"min": 8}})
    resolved = resolve([layer], "base")
    assert lint(resolved) == ()


def test_missing_required_nested_key_reported() -> None:
    layer = ConfigLayer("base", {"db": {"host": "x"}})
    resolved = resolve([layer], "base")
    findings = lint(resolved, required=("db.host", "db.port"))
    assert findings == (Finding("db.port", "missing-required", "high", "required key is missing", None),)


def test_unused_override_clean_when_present() -> None:
    layer = ConfigLayer("base", {"log": {"level": "info"}})
    resolved = resolve([layer], "base")
    assert lint(resolved, override_keys=("log.level",)) == ()


@pytest.mark.parametrize("bad", ["", "a..b", ".a", 7])
def test_malformed_lint_paths_rejected(bad: object) -> None:
    resolved = resolve([ConfigLayer("base", {"a": 1})], "base")
    with pytest.raises(ValueError):
        lint(resolved, required=(bad,))  # type: ignore[arg-type]


def test_lint_rejects_non_resolved_input() -> None:
    with pytest.raises(TypeError):
        lint({"a": 1})  # type: ignore[arg-type]
