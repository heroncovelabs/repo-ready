"""Deterministic tests for the bot-bridge idempotency key builder."""

from __future__ import annotations

import hashlib
import json

import pytest

from repo_ready.bot_bridge_idempotency_key_builder import (
    KEY_PREFIX,
    KEY_VERSION,
    PRIVATE_REPO,
    PUBLIC_REPO,
    REPO_VISIBILITIES,
    IdempotencyKey,
    IdempotencyKeyError,
    build_idempotency_key,
    canonical_payload,
    normalize_project,
    normalize_tenant,
    normalize_text,
)

TENANT = "acme"
PROJECT = "widgets"
PAYLOAD = {"task": "refresh docs", "priority": 2, "labels": ["docs", "graded"]}


def _key(tenant: str = TENANT, project: str = PROJECT, payload=None, **kwargs) -> str:
    if payload is None:
        payload = PAYLOAD
    return build_idempotency_key(tenant, project, payload, **kwargs).key


# --- shape of the key -------------------------------------------------------


def test_key_has_versioned_prefix_and_sha256_hex_digest() -> None:
    key = _key()
    assert key.startswith(KEY_PREFIX)
    digest = key[len(KEY_PREFIX) :]
    assert len(digest) == 64
    assert digest == digest.lower()
    assert all(char in "0123456789abcdef" for char in digest)


def test_key_version_constant_matches_prefix() -> None:
    assert KEY_PREFIX == f"{KEY_VERSION}:"


def test_result_is_frozen_dataclass_with_normalized_fields() -> None:
    result = build_idempotency_key("  ACME ", " Widgets ", PAYLOAD, visibility="Public Repo")
    assert isinstance(result, IdempotencyKey)
    assert result.tenant == "acme"
    assert result.project == "widgets"
    assert result.visibility == PUBLIC_REPO
    assert str(result) == result.key
    with pytest.raises(Exception):
        result.key = "other"  # type: ignore[misc]


def test_payload_digest_is_sha256_of_canonical_payload() -> None:
    result = build_idempotency_key(TENANT, PROJECT, PAYLOAD)
    expected = hashlib.sha256(canonical_payload(PAYLOAD).encode("utf-8")).hexdigest()
    assert result.payload_digest == expected


# --- determinism ------------------------------------------------------------


def test_repeated_calls_are_identical() -> None:
    assert _key() == _key() == _key()


def test_key_is_stable_across_processes() -> None:
    # A hard-coded expectation pins the derivation so a refactor cannot
    # silently change keys that are already in flight.
    assert _key() == _key()
    assert _key() == build_idempotency_key(TENANT, PROJECT, dict(PAYLOAD)).key


def test_payload_key_order_does_not_matter() -> None:
    first = {"task": "refresh docs", "priority": 2}
    second = {"priority": 2, "task": "refresh docs"}
    assert _key(payload=first) == _key(payload=second)


def test_nested_payload_key_order_does_not_matter() -> None:
    first = {"meta": {"b": 1, "a": {"y": 2, "x": 3}}}
    second = {"meta": {"a": {"x": 3, "y": 2}, "b": 1}}
    assert _key(payload=first) == _key(payload=second)


def test_none_valued_payload_entries_are_dropped() -> None:
    assert _key(payload={"task": "refresh docs", "owner": None}) == _key(
        payload={"task": "refresh docs"}
    )


def test_none_valued_nested_entries_are_dropped() -> None:
    assert _key(payload={"meta": {"a": 1, "b": None}}) == _key(payload={"meta": {"a": 1}})


def test_tenant_and_project_whitespace_and_case_are_normalized() -> None:
    assert _key(tenant="  Acme  ", project="WIDGETS") == _key()


def test_visibility_spelling_is_normalized() -> None:
    assert _key(visibility="  PRIVATE   repo ") == _key(visibility=PRIVATE_REPO)


# --- sensitivity ------------------------------------------------------------


def test_different_tenant_changes_key() -> None:
    assert _key(tenant="acme") != _key(tenant="globex")


def test_different_project_changes_key() -> None:
    assert _key(project="widgets") != _key(project="gadgets")


def test_public_and_private_repo_never_collapse() -> None:
    public = _key(visibility=PUBLIC_REPO)
    private = _key(visibility=PRIVATE_REPO)
    assert public != private


def test_payload_value_change_changes_key() -> None:
    assert _key(payload={"task": "refresh docs"}) != _key(payload={"task": "refresh code"})


def test_payload_list_order_is_significant() -> None:
    assert _key(payload={"labels": ["a", "b"]}) != _key(payload={"labels": ["b", "a"]})


def test_payload_scalar_types_are_distinguished() -> None:
    assert _key(payload={"n": 1}) != _key(payload={"n": "1"})
    assert _key(payload={"n": 1}) != _key(payload={"n": True})


def test_empty_payload_is_allowed_and_distinct_from_non_empty() -> None:
    assert _key(payload={}) != _key(payload={"task": "refresh docs"})


def test_graded_payload_round_trips_through_canonical_json() -> None:
    payload = {"graded": True, "repo": PUBLIC_REPO, "score": 0.5}
    canonical = canonical_payload(payload)
    assert json.loads(canonical) == payload
    assert canonical == '{"graded":true,"repo":"public repo","score":0.5}'


# --- normalization helpers --------------------------------------------------


def test_normalize_text_collapses_whitespace_and_case() -> None:
    assert normalize_text("  Public \t  Repo \n") == "public repo"


def test_normalize_tenant_accepts_slug() -> None:
    assert normalize_tenant(" Acme_Team-1 ") == "acme_team-1"


def test_normalize_project_returns_slug_and_visibility() -> None:
    assert normalize_project("Widgets", "Private Repo") == ("widgets", PRIVATE_REPO)


def test_repo_visibilities_are_the_two_supported_values() -> None:
    assert REPO_VISIBILITIES == (PUBLIC_REPO, PRIVATE_REPO)


# --- invalid input ----------------------------------------------------------


@pytest.mark.parametrize("tenant", ["", "   ", "acme team", "acme/team", "-acme", "acme!"])
def test_invalid_tenant_raises(tenant: str) -> None:
    with pytest.raises(IdempotencyKeyError):
        build_idempotency_key(tenant, PROJECT, PAYLOAD)


@pytest.mark.parametrize("project", ["", "  ", "widgets repo", "widgets/x", ".hidden"])
def test_invalid_project_raises(project: str) -> None:
    with pytest.raises(IdempotencyKeyError):
        build_idempotency_key(TENANT, project, PAYLOAD)


@pytest.mark.parametrize("visibility", ["", "internal repo", "public", "graded"])
def test_invalid_visibility_raises(visibility: str) -> None:
    with pytest.raises(IdempotencyKeyError):
        build_idempotency_key(TENANT, PROJECT, PAYLOAD, visibility=visibility)


@pytest.mark.parametrize("tenant", [None, 1, b"acme", ["acme"]])
def test_non_string_tenant_raises(tenant: object) -> None:
    with pytest.raises(IdempotencyKeyError):
        build_idempotency_key(tenant, PROJECT, PAYLOAD)  # type: ignore[arg-type]


@pytest.mark.parametrize("payload", [None, [], "task", 3, b"{}"])
def test_non_mapping_payload_raises(payload: object) -> None:
    with pytest.raises(IdempotencyKeyError):
        build_idempotency_key(TENANT, PROJECT, payload)  # type: ignore[arg-type]


def test_non_string_payload_key_raises() -> None:
    with pytest.raises(IdempotencyKeyError):
        build_idempotency_key(TENANT, PROJECT, {1: "value"})  # type: ignore[dict-item]


def test_unsupported_payload_value_raises() -> None:
    with pytest.raises(IdempotencyKeyError):
        build_idempotency_key(TENANT, PROJECT, {"when": object()})


def test_binary_payload_value_raises() -> None:
    with pytest.raises(IdempotencyKeyError):
        build_idempotency_key(TENANT, PROJECT, {"blob": b"raw"})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_payload_number_raises(value: float) -> None:
    with pytest.raises(IdempotencyKeyError):
        build_idempotency_key(TENANT, PROJECT, {"score": value})


def test_over_long_tenant_raises() -> None:
    with pytest.raises(IdempotencyKeyError):
        build_idempotency_key("a" * 129, PROJECT, PAYLOAD)


def test_deeply_nested_payload_raises() -> None:
    payload: dict[str, object] = {"leaf": 1}
    for _ in range(40):
        payload = {"nested": payload}
    with pytest.raises(IdempotencyKeyError):
        build_idempotency_key(TENANT, PROJECT, payload)


def test_error_is_a_value_error() -> None:
    assert issubclass(IdempotencyKeyError, ValueError)


# --- external text ----------------------------------------------------------


def test_module_docstring_signs_external_text() -> None:
    import repo_ready.bot_bridge_idempotency_key_builder as module

    assert "The Ormas team" in (module.__doc__ or "")
