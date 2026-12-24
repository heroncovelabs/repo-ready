"""Lint resolved multi-environment configuration against policy rules.

Pure standard library.  :func:`lint_config` resolves an environment with
:mod:`repo_ready.config_resolver_l23_b04` (inheritance and merge only; no
interpolation, so ``${NAME}`` references stay visible) and reports a
:class:`LintFinding` per violation:

- ``secret-plaintext`` (error): a secret-like key (``password``, ``token``,
  ``api_key``, ...) holding a literal string instead of a ``${NAME}``
  reference, or any value shaped like a known credential (AWS access key id,
  GitHub token, PEM private key);
- ``production-debug`` (error): a truthy debug flag in a production
  environment (``prod``, ``production``, ``prd`` or ``live`` unless
  ``production`` is given explicitly);
- ``missing-required`` (error): a key the schema marks required that no
  layer sets;
- ``unused-override`` (warning): an override key that no inherited layer
  sets and the schema does not declare, most often a typo.

Each finding carries the exact dotted key path and the layer that set the
value (``None`` for missing keys).  Findings are sorted by severity (errors
first), then path, rule and layer, so output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

from repo_ready.config_resolver_l23_b04 import FieldSpec, Layer, inheritance_chain, lookup, merge_layers

__all__ = ["PRODUCTION_ENVIRONMENTS", "SEVERITY_ORDER", "LintFinding", "lint_config"]

PRODUCTION_ENVIRONMENTS = frozenset({"prod", "production", "prd", "live"})
SEVERITY_ORDER = {"error": 0, "warning": 1}

_SECRET_KEY_RE = re.compile(
    r"(password|passwd|secret|token|api[_-]?key|private[_-]?key|access[_-]?key|credential)", re.IGNORECASE
)
_SECRET_VALUE_RES = (
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)
_REFERENCE_ONLY_RE = re.compile(r"^\$\{[^{}]+\}$")
_DEBUG_KEY_RE = re.compile(r"(^|[_-])debug([_-]|$)", re.IGNORECASE)
_TRUTHY_STRINGS = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class LintFinding:
    """One policy violation at ``path`` set by ``layer``."""

    severity: str
    path: str
    rule: str
    layer: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _leaves(values: Mapping[str, object], prefix: str = "") -> Iterable[tuple[str, object]]:
    """Yield ``(dotted path, value)`` for every non-mapping value."""
    for key, value in values.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            yield from _leaves(value, path + ".")
        else:
            yield path, value


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    return []


def _secret_findings(path: str, value: object, layer: str | None) -> list[LintFinding]:
    texts = _strings(value)
    if any(pattern.search(text) for text in texts for pattern in _SECRET_VALUE_RES):
        return [LintFinding("error", path, "secret-plaintext", layer, "value looks like a credential")]
    key = path.rsplit(".", 1)[-1]
    if _SECRET_KEY_RE.search(key) and any(text and not _REFERENCE_ONLY_RE.match(text) for text in texts):
        return [
            LintFinding(
                "error", path, "secret-plaintext", layer,
                f"secret-like key {key!r} holds a plaintext value; use a ${{NAME}} reference",
            )
        ]
    return []


def _is_truthy(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    return value is True or (isinstance(value, int) and value == 1)


def lint_config(
    layers: Iterable[Layer],
    environment: str,
    override: Layer | None = None,
    schema: Mapping[str, FieldSpec] | None = None,
    production: bool | None = None,
) -> list[LintFinding]:
    """Return sorted policy findings for ``environment`` plus ``override``.

    Inheritance errors (cycles, unknown layers) propagate from the resolver.
    """
    schema = schema or {}
    if production is None:
        production = environment.lower() in PRODUCTION_ENVIRONMENTS
    chain = inheritance_chain(layers, environment)
    _, inherited_provenance = merge_layers(chain)
    values, provenance = merge_layers(chain + [override] if override is not None else chain)

    findings: list[LintFinding] = []
    for path, value in _leaves(values):
        layer = provenance.get(path)
        findings.extend(_secret_findings(path, value, layer))
        if production and _DEBUG_KEY_RE.search(path.rsplit(".", 1)[-1]) and _is_truthy(value):
            findings.append(
                LintFinding("error", path, "production-debug", layer, f"debug flag enabled in {environment!r}")
            )
    for path, spec in schema.items():
        if spec.required and not lookup(values, path)[0]:
            findings.append(LintFinding("error", path, "missing-required", None, "required key is not set by any layer"))
    if override is not None:
        for path, _ in _leaves(override.values):
            if path not in inherited_provenance and path not in schema:
                findings.append(
                    LintFinding(
                        "warning", path, "unused-override", override.name,
                        "override key is not set by any inherited layer or declared in the schema",
                    )
                )
    return sorted(findings, key=lambda f: (SEVERITY_ORDER[f.severity], f.path, f.rule, f.layer or ""))
