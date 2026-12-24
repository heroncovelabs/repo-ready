"""Tests for the config inheritance resolver and policy linter."""

from __future__ import annotations

import pytest

from repo_ready.config_linter_l23_c04 import LintFinding, lint_config
from repo_ready.config_resolver_l23_c04 import (
    ConfigResolutionError,
    FieldSpec,
    ValidationIssue,
    deep_merge,
    interpolate,
    resolve_config,
)


def _layers() -> dict:
    return {
        "base": {"db": {"host": "localhost", "port": 5432}, "debug": False},
        "prod": {"db": {"host": "db.prod"}},
        "override": {"db": {"port": 6543}},
    }


# ---------------------------------------------------------------- deep merge


def test_deep_merge_merges_nested_mappings_and_replaces_scalars() -> None:
    base = {"a": {"x": 1, "y": 2}, "b": 1}
    override = {"a": {"y": 3}, "c": 4}
    assert deep_merge(base, override) == {"a": {"x": 1, "y": 3}, "b": 1, "c": 4}


def test_deep_merge_does_not_mutate_inputs() -> None:
    base = {"a": {"x": 1}}
    override = {"a": {"y": 2}}
    deep_merge(base, override)
    assert base == {"a": {"x": 1}}
    assert override == {"a": {"y": 2}}


def test_deep_merge_replaces_mapping_with_scalar() -> None:
    assert deep_merge({"a": {"x": 1}}, {"a": 5}) == {"a": 5}


# ---------------------------------------------------------------- inheritance and provenance


def test_base_environment_override_chain_with_provenance() -> None:
    result = resolve_config(_layers(), "prod")
    assert result.values == {"db": {"host": "db.prod", "port": 6543}, "debug": False}
    assert result.provenance == {"db.host": "prod", "db.port": "override", "debug": "base"}
    assert result.ok
    assert result.issues == ()


def test_provenance_keys_are_sorted() -> None:
    result = resolve_config(_layers(), "prod")
    assert list(result.provenance) == sorted(result.provenance)


def test_base_environment_skips_second_base_layer() -> None:
    result = resolve_config(_layers(), "base")
    assert result.values == {"db": {"host": "localhost", "port": 6543}, "debug": False}
    assert result.provenance == {"db.host": "base", "db.port": "override", "debug": "base"}


def test_missing_override_and_base_are_optional() -> None:
    result = resolve_config({"staging": {"debug": True}}, "staging")
    assert result.values == {"debug": True}
    assert result.provenance == {"debug": "staging"}


def test_extends_inherits_parent_and_records_its_provenance() -> None:
    layers = {
        "common": {"log": "info"},
        "base": {"extends": "common", "db": {"host": "x"}},
        "dev": {"extends": ["base"], "log": "debug"},
    }
    result = resolve_config(layers, "dev")
    assert result.values == {"log": "debug", "db": {"host": "x"}}
    assert result.provenance == {"db.host": "base", "log": "dev"}


def test_extends_as_single_string() -> None:
    layers = {"common": {"a": 1}, "dev": {"extends": "common"}}
    result = resolve_config(layers, "dev")
    assert result.values == {"a": 1}
    assert result.provenance == {"a": "common"}


def test_inheritance_cycle_is_detected() -> None:
    layers = {"base": {"extends": "dev"}, "dev": {"extends": "base"}}
    with pytest.raises(ConfigResolutionError, match="inheritance cycle: base -> dev -> base"):
        resolve_config(layers, "dev")


def test_self_inheritance_is_a_cycle() -> None:
    with pytest.raises(ConfigResolutionError, match="inheritance cycle: dev -> dev"):
        resolve_config({"dev": {"extends": "dev"}}, "dev")


def test_unknown_environment_is_rejected() -> None:
    with pytest.raises(ConfigResolutionError, match="unknown environment layer: 'prod'"):
        resolve_config({"base": {}}, "prod")


def test_unknown_parent_is_rejected() -> None:
    with pytest.raises(ConfigResolutionError, match="unknown layer: 'ghost'"):
        resolve_config({"dev": {"extends": "ghost"}}, "dev")


def test_empty_environment_name_is_rejected() -> None:
    with pytest.raises(ConfigResolutionError, match="non-empty string"):
        resolve_config({"base": {}}, "")


def test_malformed_extends_is_rejected() -> None:
    with pytest.raises(ConfigResolutionError, match="'extends' must be"):
        resolve_config({"dev": {"extends": 3}}, "dev")


def test_empty_parent_name_is_rejected() -> None:
    with pytest.raises(ConfigResolutionError, match="empty parent name"):
        resolve_config({"dev": {"extends": [""]}}, "dev")


def test_non_mapping_layer_is_rejected() -> None:
    with pytest.raises(ConfigResolutionError, match="must be a mapping"):
        resolve_config({"dev": ["a"]}, "dev")


# ---------------------------------------------------------------- interpolation


def test_interpolate_replaces_references() -> None:
    assert interpolate("postgres://${HOST}:${PORT}", {"HOST": "db", "PORT": "5432"}) == "postgres://db:5432"


def test_interpolate_leaves_plain_text_alone() -> None:
    assert interpolate("no references here", {}) == "no references here"


def test_interpolate_missing_variable_fails_closed() -> None:
    with pytest.raises(ConfigResolutionError, match="unresolved variable\\(s\\): B"):
        interpolate("${A}-${B}", {"A": "1"})


def test_resolve_interpolates_values_from_env() -> None:
    layers = {"prod": {"url": "postgres://${DB_HOST}/app"}}
    result = resolve_config(layers, "prod", env={"DB_HOST": "db.internal"})
    assert result.values == {"url": "postgres://db.internal/app"}


def test_resolve_unresolved_variable_raises() -> None:
    layers = {"prod": {"url": "${DB_URL}"}}
    with pytest.raises(ConfigResolutionError, match="DB_URL"):
        resolve_config(layers, "prod", env={})


def test_resolve_without_env_and_no_references_is_fine() -> None:
    assert resolve_config({"prod": {"a": "b"}}, "prod").values == {"a": "b"}


# ---------------------------------------------------------------- schema validation


def _schema() -> dict[str, FieldSpec]:
    return {
        "debug": FieldSpec("bool"),
        "level": FieldSpec("enum", choices=("low", "high")),
        "missing_req": FieldSpec("str", required=True),
        "name": FieldSpec("str", required=True),
        "port": FieldSpec("int", required=True),
        "ratio": FieldSpec("range", minimum=0, maximum=1),
    }


def test_schema_reports_type_enum_range_and_required_issues_sorted() -> None:
    layers = {"prod": {"port": "80", "debug": 1, "level": "mid", "ratio": 1.5, "name": "svc"}}
    result = resolve_config(layers, "prod", schema=_schema())
    assert not result.ok
    assert result.issues == (
        ValidationIssue("debug", "prod", "expected bool, got int"),
        ValidationIssue("level", "prod", "value 'mid' not one of ['low', 'high']"),
        ValidationIssue("missing_req", "", "required key is missing"),
        ValidationIssue("port", "prod", "expected int, got str"),
        ValidationIssue("ratio", "prod", "value 1.5 above maximum 1"),
    )


def test_schema_valid_values_produce_no_issues() -> None:
    layers = {"prod": {"port": 80, "debug": False, "level": "low", "ratio": 0, "name": "svc", "missing_req": "x"}}
    result = resolve_config(layers, "prod", schema=_schema())
    assert result.ok
    assert result.issues == ()


def test_bool_is_not_an_int_and_range_lower_bound_is_inclusive() -> None:
    schema = {"port": FieldSpec("int"), "ratio": FieldSpec("range", minimum=0, maximum=1)}
    result = resolve_config({"prod": {"port": True, "ratio": 0}}, "prod", schema=schema)
    assert result.issues == (ValidationIssue("port", "prod", "expected int, got bool"),)


def test_range_below_minimum_is_reported() -> None:
    schema = {"ratio": FieldSpec("range", minimum=0, maximum=1)}
    result = resolve_config({"prod": {"ratio": -0.5}}, "prod", schema=schema)
    assert result.issues == (ValidationIssue("ratio", "prod", "value -0.5 below minimum 0"),)


def test_float_field_accepts_int_and_float() -> None:
    schema = {"timeout": FieldSpec("float")}
    assert resolve_config({"prod": {"timeout": 3}}, "prod", schema=schema).ok
    assert resolve_config({"prod": {"timeout": 2.5}}, "prod", schema=schema).ok
    assert not resolve_config({"prod": {"timeout": "2"}}, "prod", schema=schema).ok


def test_mapping_where_leaf_expected_is_reported() -> None:
    schema = {"db": FieldSpec("str")}
    result = resolve_config({"prod": {"db": {"host": "x"}}}, "prod", schema=schema)
    assert result.issues == (ValidationIssue("db", "", "expected a leaf value, got a mapping"),)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "text"},
        {"kind": "enum"},
        {"kind": "range"},
        {"kind": "range", "minimum": 5, "maximum": 1},
        {"kind": "range", "minimum": True},
    ],
)
def test_invalid_field_specs_are_rejected(kwargs: dict) -> None:
    with pytest.raises(ConfigResolutionError):
        FieldSpec(**kwargs)


# ---------------------------------------------------------------- linter: secrets


def test_plaintext_secret_is_flagged_with_layer() -> None:
    layers = {"base": {"db": {"password": "hunter2"}}, "prod": {}}
    resolved = resolve_config(layers, "prod")
    findings = lint_config(resolved, "prod", layers=layers)
    assert findings == [
        LintFinding("db.password", "secret-plaintext", "high", "secret-named key holds a plaintext value", "base")
    ]


def test_interpolated_secret_reference_is_not_flagged() -> None:
    layers = {"prod": {"api_token": "${API_TOKEN}"}}
    resolved = resolve_config(layers, "prod", env={"API_TOKEN": "abc"})
    assert lint_config(resolved, "prod", layers=layers) == []


def test_empty_secret_value_is_not_flagged() -> None:
    layers = {"prod": {"secret": ""}}
    resolved = resolve_config(layers, "prod")
    assert lint_config(resolved, "prod", layers=layers) == []


def test_non_secret_plaintext_is_not_flagged() -> None:
    layers = {"prod": {"region": "eu-west-1"}}
    resolved = resolve_config(layers, "prod")
    assert lint_config(resolved, "prod", layers=layers) == []


def test_secret_without_layers_is_still_checked_on_values() -> None:
    layers = {"prod": {"client_secret": "plain"}}
    resolved = resolve_config(layers, "prod")
    findings = lint_config(resolved, "prod")
    assert [(f.path, f.rule) for f in findings] == [("client_secret", "secret-plaintext")]
    assert findings[0].layer == "prod"


# ---------------------------------------------------------------- linter: debug in production


def test_debug_enabled_in_production_is_flagged() -> None:
    layers = {"base": {"x": 1}, "production": {"debug": True}}
    resolved = resolve_config(layers, "production")
    findings = lint_config(resolved, "production", layers=layers)
    assert findings == [
        LintFinding("debug", "debug-enabled-prod", "high", "debug flag is enabled in production", "production")
    ]


def test_debug_enabled_in_prod_is_flagged_for_nested_key() -> None:
    layers = {"prod": {"app": {"debug": True}}}
    resolved = resolve_config(layers, "prod")
    findings = lint_config(resolved, "prod")
    assert [(f.path, f.rule) for f in findings] == [("app.debug", "debug-enabled-prod")]


def test_debug_enabled_outside_production_is_not_flagged() -> None:
    layers = {"dev": {"debug": True}}
    resolved = resolve_config(layers, "dev")
    assert lint_config(resolved, "dev") == []


def test_debug_false_in_production_is_not_flagged() -> None:
    layers = {"prod": {"debug": False}}
    resolved = resolve_config(layers, "prod")
    assert lint_config(resolved, "prod") == []


# ---------------------------------------------------------------- linter: missing required


def test_missing_required_key_is_flagged() -> None:
    schema = {"name": FieldSpec("str", required=True)}
    layers = {"prod": {"x": 1}}
    resolved = resolve_config(layers, "prod", schema=schema)
    findings = lint_config(resolved, "prod", schema=schema)
    assert findings == [LintFinding("name", "missing-required", "high", "required key is missing", "")]


def test_present_required_key_is_not_flagged() -> None:
    schema = {"db.host": FieldSpec("str", required=True)}
    layers = {"prod": {"db": {"host": "x"}}}
    resolved = resolve_config(layers, "prod", schema=schema)
    assert lint_config(resolved, "prod", schema=schema) == []


def test_optional_missing_key_is_not_flagged() -> None:
    schema = {"name": FieldSpec("str")}
    resolved = resolve_config({"prod": {}}, "prod", schema=schema)
    assert lint_config(resolved, "prod", schema=schema) == []


# ---------------------------------------------------------------- linter: unused override


def test_unused_override_key_is_flagged() -> None:
    layers = {"base": {"a": 1}, "prod": {"b": 2}, "override": {"a": 3, "c": 4}}
    resolved = resolve_config(layers, "prod")
    findings = lint_config(resolved, "prod", layers=layers)
    assert findings == [LintFinding("c", "unused-override", "low", "override sets a key no lower layer defines", "override")]


def test_override_of_base_key_is_not_unused() -> None:
    layers = {"base": {"a": 1}, "prod": {}, "override": {"a": 3}}
    resolved = resolve_config(layers, "prod")
    assert lint_config(resolved, "prod", layers=layers) == []


def test_unused_override_rule_skipped_without_layers() -> None:
    layers = {"base": {}, "prod": {}, "override": {"c": 4}}
    resolved = resolve_config(layers, "prod")
    assert lint_config(resolved, "prod") == []


# ---------------------------------------------------------------- linter: ordering and input checks


def test_findings_are_sorted_by_path_then_rule() -> None:
    schema = {"zz": FieldSpec("str", required=True)}
    layers = {"base": {"token": "abc", "debug": True}, "prod": {}}
    resolved = resolve_config(layers, "prod", schema=schema)
    findings = lint_config(resolved, "prod", schema=schema, layers=layers)
    assert [(f.path, f.rule) for f in findings] == [
        ("debug", "debug-enabled-prod"),
        ("token", "secret-plaintext"),
        ("zz", "missing-required"),
    ]


def test_linter_rejects_empty_environment() -> None:
    resolved = resolve_config({"prod": {}}, "prod")
    with pytest.raises(ValueError, match="non-empty"):
        lint_config(resolved, "  ")
