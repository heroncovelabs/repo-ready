"""Policy linter for layered environment configuration.

Pure standard library, built on :mod:`repo_ready.config_resolver_l23_a04`.
:func:`lint_config` checks one environment and :func:`lint_matrix` several.
Rules:

- ``secret-plaintext`` (error): a secret-looking key or value written literally
  in any applied layer, even one that is later overridden.  Values made only of
  ``${...}`` references to variables are fine;
- ``production-debug`` (error): a debug flag switched on, or a ``debug`` or
  ``trace`` log level, in the effective config of a production environment (one
  that is, or inherits from, a production layer);
- ``missing-required-key`` (error): a required schema key is absent;
- ``schema-violation`` (error): a value has the wrong type, choice or range;
- ``unused-override-key`` (warning): a key in an inheriting layer that repeats
  the inherited value, or that overrides nothing and is neither declared in the
  schema nor referenced.

Findings are sorted, carry exact dotted key paths (``[i]`` for list items) and
the responsible layer, and never include config values.  Cycles and unresolved
variables are not findings: they raise, so a broken config cannot pass.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

from repo_ready.config_resolver_l23_a04 import (
    ResolvedConfig,
    iter_leaves,
    merge_layer,
    references,
    resolve_config,
    validate_schema,
)

__all__ = ["PRODUCTION_ENVIRONMENTS", "LintFinding", "lint_config", "lint_matrix"]

PRODUCTION_ENVIRONMENTS = frozenset({"prod", "production"})

_SECRET_KEY_RE = re.compile(
    r"(?:^|_)(?:password|passwd|pwd|passphrase|secrets?|token|api_?key|private_?key|"
    r"access_?key|secret_?key|credentials?|connection_string)$"
)
_SECRET_VALUE_RE = re.compile(
    r"AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,}|"
    r"xox[abprs]-[A-Za-z0-9-]{10,}|\bsk-[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
_URL_PASSWORD_RE = re.compile(r"[a-z][a-z0-9+.-]*://[^/\s:@]*:([^/\s@]+)@", re.IGNORECASE)
_REFERENCE_RE = re.compile(r"(?<!\$)\$\{[A-Za-z_][A-Za-z0-9_.-]*\}")
_DEBUG_KEY_RE = re.compile(r"(?:^|_)debug(?:_mode|_enabled)?$")
_LOG_LEVEL_RE = re.compile(r"(?:^|_)log(?:ging)?_?level$")
_TRUTHY = frozenset({"true", "1", "yes", "on"})


@dataclass(frozen=True)
class LintFinding:
    """One policy violation; ``layer`` is the layer responsible for it."""

    environment: str
    path: str
    rule: str
    severity: str
    layer: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _sort_key(finding: LintFinding) -> tuple[str, ...]:
    return (finding.environment, finding.path, finding.rule, finding.layer, finding.message)


def _normalize_key(key: str) -> str:
    """Return ``apiKey`` and ``API-KEY`` alike as ``api_key``."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key).replace("-", "_").lower()


def _walk(value: object, path: str, keys: tuple[str, ...]):
    """Yield ``(path, keys, scalar)`` through mappings and lists."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _walk(item, f"{path}.{key}" if path else key, (*keys, _normalize_key(key)))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk(item, f"{path}[{index}]", keys)
    else:
        yield path, keys, value


def _is_secret_key(keys: tuple[str, ...]) -> bool:
    if not keys:
        return False
    return bool(_SECRET_KEY_RE.search(keys[-1])) or any(k in ("secrets", "credentials") for k in keys[:-1])


def _secret_findings(resolved: ResolvedConfig, variables: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """Return ``(path, layer, reason)`` for literal secrets in any applied layer."""
    found: list[tuple[str, str, str]] = []
    merged: dict[str, object] = {}
    owners: dict[tuple, str] = {}
    for layer in resolved.layers:
        merge_layer(merged, layer.values, layer.name, owners)
    raw = {".".join(path): (value, owners[path]) for path, value in iter_leaves(merged)}

    for layer in resolved.layers:
        for path, keys, value in _walk(layer.values, "", ()):
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                continue
            text = str(value)
            if _SECRET_VALUE_RE.search(text):
                found.append((path, layer.name, "value looks like a credential"))
            elif any(not _REFERENCE_RE.fullmatch(m) for m in _URL_PASSWORD_RE.findall(text)):
                found.append((path, layer.name, "URL embeds a plaintext password"))
            elif _is_secret_key(keys) and not _URL_PASSWORD_RE.search(text):
                if _REFERENCE_RE.sub("", text).strip(" :/-_"):
                    found.append((path, layer.name, "secret-like key holds a plaintext value"))
                    continue
                # A reference to another config key only moves the literal there.
                pending, seen = references(text), set()
                while pending:
                    name = pending.pop()
                    if name in seen or name in variables or name not in raw:
                        continue
                    seen.add(name)
                    target, owner = raw[name]
                    if _REFERENCE_RE.sub("", str(target)).strip(" :/-_"):
                        found.append((name, owner, f"plaintext value is used as a secret by {path}"))
                    pending.extend(references(str(target)))
    return found


def _is_debug(keys: tuple[str, ...], value: object) -> bool:
    if not keys:
        return False
    last = keys[-1]
    if _LOG_LEVEL_RE.search(last) or (last == "level" and keys[-2:-1] in (("log",), ("logging",))):
        return isinstance(value, str) and value.strip().lower() in ("debug", "trace")
    flag = _DEBUG_KEY_RE.search(last) or last == "enable_debug" or (
        last == "enabled" and len(keys) > 1 and _DEBUG_KEY_RE.search(keys[-2])
    )
    if not flag:
        return False
    return value is True or str(value).strip().lower() in _TRUTHY


def _same(left: object, right: object) -> bool:
    """Equality that does not treat ``1``, ``1.0`` and ``True`` as identical."""
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(map(_same, left, right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    return left == right


def _unused_overrides(resolved: ResolvedConfig, schema: Mapping[str, object]) -> list[tuple[str, str, str]]:
    used: set[str] = set(schema)
    for layer in resolved.layers:
        for _, _, value in _walk(layer.values, "", ()):
            if isinstance(value, str):
                used.update(references(value))
    found: list[tuple[str, str, str]] = []
    inherited: dict[str, object] = {}
    owners: dict[tuple, str] = {}
    for layer in resolved.layers:
        if layer.extends:
            for path, value in iter_leaves(layer.values):
                dotted = ".".join(path)
                node: object = inherited
                new = False
                for key in path:
                    if not isinstance(node, dict):
                        break  # a mapping replaces an inherited scalar
                    if key not in node:
                        new = node != {} or node is inherited
                        break
                    node = node[key]
                else:
                    # An empty mapping merged onto a mapping changes nothing.
                    if _same(node, value) or (value == {} and isinstance(node, dict)):
                        found.append((dotted, layer.name, "repeats the inherited value"))
                if new and not any(u == dotted or u.startswith(dotted + ".") for u in used):
                    found.append(
                        (dotted, layer.name, "overrides nothing inherited and is not declared or referenced")
                    )
        merge_layer(inherited, layer.values, layer.name, owners)
    return found


def lint_config(
    layers: Mapping[str, object],
    environment: str,
    *,
    overrides: Mapping[str, object] | None = None,
    variables: Mapping[str, object] | None = None,
    schema: Mapping[str, object] | None = None,
    production_environments: Iterable[str] = PRODUCTION_ENVIRONMENTS,
) -> list[LintFinding]:
    """Return the sorted findings for one environment.

    Raises :class:`~repo_ready.config_resolver_l23_a04.ConfigError` when the
    config cannot be resolved.
    """
    schema = schema or {}
    resolved = resolve_config(
        layers, environment, overrides=overrides, variables=variables, schema=schema, validate=False
    )
    findings: set[LintFinding] = set()

    def add(path: str, rule: str, severity: str, layer: str, message: str) -> None:
        findings.add(LintFinding(environment, path, rule, severity, layer, message))

    for path, layer, reason in _secret_findings(resolved, variables or {}):
        add(path, "secret-plaintext", "error", layer, reason)

    production = set(production_environments)
    if any(layer.name in production for layer in resolved.layers):
        for path, keys, value in _walk(resolved.values, "", ()):
            if _is_debug(keys, value):
                layer = resolved.provenance[path.split("[")[0]]
                add(path, "production-debug", "error", layer, "debug setting is enabled in production")

    for violation in validate_schema(resolved.values, schema):
        rule = "missing-required-key" if violation.code == "missing" else "schema-violation"
        # An absent key has no provenance, so it is charged to the environment.
        layer = resolved.provenance.get(violation.path, environment)
        add(violation.path, rule, "error", layer, violation.message)

    for path, layer, reason in _unused_overrides(resolved, schema):
        add(path, "unused-override-key", "warning", layer, reason)

    return sorted(findings, key=_sort_key)


def lint_matrix(
    layers: Mapping[str, object],
    environments: Iterable[str] | None = None,
    **options: object,
) -> list[LintFinding]:
    """Lint several environments, by default every layer nothing else extends.

    ``options`` are passed to :func:`lint_config`.  If every layer is extended
    by another (so there is a cycle), all layers are linted and it raises.
    """
    if environments is None:
        parents: set[str] = set()
        for spec in layers.values():
            extends = spec.get("extends") if isinstance(spec, Mapping) else None
            if isinstance(extends, str):
                parents.add(extends)
            elif isinstance(extends, (list, tuple)):
                parents.update(p for p in extends if isinstance(p, str))
        environments = [name for name in layers if name not in parents] or list(layers)
    findings: list[LintFinding] = []
    for environment in sorted(set(environments)):
        findings.extend(lint_config(layers, environment, **options))
    return findings
