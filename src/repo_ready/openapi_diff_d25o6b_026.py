"""Compare two OpenAPI 3.x documents (a supported subset) for API changes.

Pure standard library.  :func:`diff_openapi` takes the *base* and *candidate*
documents as mappings (as returned by :func:`json.loads`) and returns an
:class:`OpenApiDiffReport` listing every difference it understands, each
classified as breaking or non-breaking.

Compared surface
----------------
``paths``
    Path keys, HTTP methods under each path, parameters (keyed by ``in`` and
    ``name``, path-level parameters overridden by operation-level ones),
    request body schemas per media type, and response status codes with the
    schemas of each response's media types.
Schemas
    ``type``, ``enum``, object ``properties`` and their ``required`` lists,
    and array ``items``, recursively.  Local ``$ref`` pointers such as
    ``#/components/schemas/Pet`` are resolved; a recursive reference is
    expanded once per pair of references.  ``allOf``/``oneOf``/``anyOf`` are
    not interpreted.

Classification
--------------
==============  ==================================================================
section         breaking kinds
==============  ==================================================================
path            ``removed``
operation       ``removed``
parameter       ``removed``, ``required_added``, ``became_required``,
                ``type_changed``, ``enum_added``, ``enum_narrowed``
request_field   ``removed``, ``required_added``, ``became_required``,
                ``type_changed``, ``enum_added``, ``enum_narrowed``
response        ``removed``
response_property
                ``removed``, ``became_optional``, ``type_changed``,
                ``enum_added``, ``enum_narrowed``
==============  ==================================================================

Every other change is non-breaking: added paths, operations, parameters
(optional ones), request fields (optional ones), responses and response
properties; a parameter or field that became optional; an enum value added
to an existing enum (``enum_widened``) or the enum dropped entirely
(``enum_removed``).  An enum that a response property gains where it had
none counts as narrowing and is breaking.  Path parameters are always
required.

The ``kind`` values are: ``added``, ``removed``, ``required_added``,
``became_required``, ``became_optional``, ``type_changed``, ``enum_added``,
``enum_removed``, ``enum_narrowed``, ``enum_widened``.

Changes are returned sorted by path, method, section, subject, kind and
detail, so the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_BREAKING_KINDS: dict[str, frozenset[str]] = {
    "path": frozenset({"removed"}),
    "operation": frozenset({"removed"}),
    "parameter": frozenset(
        {"removed", "required_added", "became_required", "type_changed", "enum_added", "enum_narrowed"}
    ),
    "request_field": frozenset(
        {"removed", "required_added", "became_required", "type_changed", "enum_added", "enum_narrowed"}
    ),
    "response": frozenset({"removed"}),
    "response_property": frozenset(
        {"removed", "became_optional", "type_changed", "enum_added", "enum_narrowed"}
    ),
}


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``section`` names the part of the API (``path``, ``operation``,
    ``parameter``, ``request_field``, ``response``, ``response_property``),
    ``kind`` what happened to it, ``path`` the path key, ``method`` the
    lower-case HTTP method or ``None`` for path-level changes, ``subject`` the
    parameter (``query:limit``), status code (``404``) or schema field
    (``body:application/json.address.zip``) concerned, and ``detail`` a short
    human-readable note.
    """

    section: str
    kind: str
    path: str
    method: str | None
    subject: str
    breaking: bool
    detail: str = ""

    def sort_key(self) -> tuple[str, str, str, str, str, str]:
        return (self.path, self.method or "", self.section, self.subject, self.kind, self.detail)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records plus the gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if not change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """True when at least one change is breaking; the gate verdict."""
        return any(change.breaking for change in self.changes)


class _Context:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self.docs = {"base": base, "candidate": candidate}
        self.out: list[ChangeRecord] = []
        self.active: set[tuple[str | None, str | None]] = set()


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiffReport:
    """Compare two OpenAPI documents and return their sorted differences."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents (mappings)")
    ctx = _Context(base, candidate)
    base_paths = _mapping(base.get("paths"))
    cand_paths = _mapping(candidate.get("paths"))

    for path in sorted(set(base_paths) - set(cand_paths)):
        _record(ctx, "path", "removed", path, None, "", "path removed")
    for path in sorted(set(cand_paths) - set(base_paths)):
        _record(ctx, "path", "added", path, None, "", "path added")
    for path in sorted(set(base_paths) & set(cand_paths)):
        _diff_path(ctx, path, base_paths[path], cand_paths[path])

    ctx.out.sort(key=ChangeRecord.sort_key)
    return OpenApiDiffReport(changes=tuple(ctx.out))


def _record(
    ctx: _Context,
    section: str,
    kind: str,
    path: str,
    method: str | None,
    subject: str,
    detail: str,
) -> None:
    breaking = kind in _BREAKING_KINDS[section]
    ctx.out.append(ChangeRecord(section, kind, path, method, subject, breaking, detail))


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _diff_path(ctx: _Context, path: str, base_item: Any, cand_item: Any) -> None:
    base_item = _mapping(base_item)
    cand_item = _mapping(cand_item)
    base_methods = {m: base_item[m] for m in HTTP_METHODS if m in base_item}
    cand_methods = {m: cand_item[m] for m in HTTP_METHODS if m in cand_item}

    for method in sorted(set(base_methods) - set(cand_methods)):
        _record(ctx, "operation", "removed", path, method, "", "operation removed")
    for method in sorted(set(cand_methods) - set(base_methods)):
        _record(ctx, "operation", "added", path, method, "", "operation added")
    for method in sorted(set(base_methods) & set(cand_methods)):
        _diff_operation(
            ctx,
            path,
            method,
            _mapping(base_methods[method]),
            _mapping(cand_methods[method]),
            base_item.get("parameters"),
            cand_item.get("parameters"),
        )


def _diff_operation(
    ctx: _Context,
    path: str,
    method: str,
    base_op: Mapping[str, Any],
    cand_op: Mapping[str, Any],
    base_path_params: Any,
    cand_path_params: Any,
) -> None:
    base_params = _effective_parameters(ctx, "base", base_path_params, base_op)
    cand_params = _effective_parameters(ctx, "candidate", cand_path_params, cand_op)
    _diff_parameters(ctx, path, method, base_params, cand_params)
    _diff_request_body(ctx, path, method, base_op, cand_op)
    _diff_responses(ctx, path, method, base_op, cand_op)


def _resolve(ctx: _Context, side: str, node: Any) -> tuple[Any, str | None]:
    """Follow local ``$ref`` pointers; return the node and the last reference used."""
    ref: str | None = None
    for _ in range(64):
        if not isinstance(node, Mapping) or "$ref" not in node:
            return node, ref
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"unsupported $ref {ref!r}: only local '#/...' pointers are resolved")
        target: Any = ctx.docs[side]
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or part not in target:
                raise ValueError(f"unresolvable $ref {ref!r} in {side} document")
            target = target[part]
        node = target
    raise ValueError("$ref chain too long or cyclic")


def _effective_parameters(
    ctx: _Context, side: str, path_params: Any, op: Mapping[str, Any]
) -> dict[tuple[str, str], Mapping[str, Any]]:
    params: dict[tuple[str, str], Mapping[str, Any]] = {}
    for source in (path_params, op.get("parameters")):
        if not isinstance(source, list):
            continue
        for raw in source:
            param, _ = _resolve(ctx, side, raw)
            if not isinstance(param, Mapping) or "name" not in param or "in" not in param:
                continue
            params[(str(param["in"]), str(param["name"]))] = param
    return params


def _is_required(param: Mapping[str, Any]) -> bool:
    return param.get("in") == "path" or param.get("required") is True


def _diff_parameters(
    ctx: _Context,
    path: str,
    method: str,
    base: Mapping[tuple[str, str], Mapping[str, Any]],
    cand: Mapping[tuple[str, str], Mapping[str, Any]],
) -> None:
    for key in sorted(set(base) - set(cand)):
        _record(ctx, "parameter", "removed", path, method, _param_subject(key), "parameter removed")
    for key in sorted(set(cand) - set(base)):
        if _is_required(cand[key]):
            _record(ctx, "parameter", "required_added", path, method, _param_subject(key),
                    "required parameter added")
        else:
            _record(ctx, "parameter", "added", path, method, _param_subject(key),
                    "optional parameter added")
    for key in sorted(set(base) & set(cand)):
        subject = _param_subject(key)
        was, now = _is_required(base[key]), _is_required(cand[key])
        if not was and now:
            _record(ctx, "parameter", "became_required", path, method, subject, "parameter became required")
        elif was and not now:
            _record(ctx, "parameter", "became_optional", path, method, subject, "parameter became optional")
        _diff_schema(
            ctx, "parameter", path, method, subject,
            base[key].get("schema"), cand[key].get("schema"),
        )


def _param_subject(key: tuple[str, str]) -> str:
    return f"{key[0]}:{key[1]}"


def _diff_request_body(
    ctx: _Context, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
) -> None:
    base_body, _ = _resolve(ctx, "base", base_op.get("requestBody"))
    cand_body, _ = _resolve(ctx, "candidate", cand_op.get("requestBody"))
    base_content = _mapping(_mapping(base_body).get("content"))
    cand_content = _mapping(_mapping(cand_body).get("content"))
    for media in sorted(set(base_content) & set(cand_content)):
        _diff_schema(
            ctx, "request_field", path, method, f"body:{media}",
            _mapping(base_content[media]).get("schema"),
            _mapping(cand_content[media]).get("schema"),
        )


def _diff_responses(
    ctx: _Context, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
) -> None:
    base_responses = {str(k): v for k, v in _mapping(base_op.get("responses")).items()}
    cand_responses = {str(k): v for k, v in _mapping(cand_op.get("responses")).items()}
    for status in sorted(set(base_responses) - set(cand_responses)):
        _record(ctx, "response", "removed", path, method, status, f"response {status} removed")
    for status in sorted(set(cand_responses) - set(base_responses)):
        _record(ctx, "response", "added", path, method, status, f"response {status} added")
    for status in sorted(set(base_responses) & set(cand_responses)):
        base_resp, _ = _resolve(ctx, "base", base_responses[status])
        cand_resp, _ = _resolve(ctx, "candidate", cand_responses[status])
        base_content = _mapping(_mapping(base_resp).get("content"))
        cand_content = _mapping(_mapping(cand_resp).get("content"))
        for media in sorted(set(base_content) & set(cand_content)):
            _diff_schema(
                ctx, "response_property", path, method, f"{status}:{media}",
                _mapping(base_content[media]).get("schema"),
                _mapping(cand_content[media]).get("schema"),
                )


def _diff_schema(
    ctx: _Context,
    section: str,
    path: str,
    method: str | None,
    subject: str,
    base_node: Any,
    cand_node: Any,
) -> None:
    """Diff two schema nodes, recursing into object properties and array items."""
    base, base_ref = _resolve(ctx, "base", base_node if base_node is not None else {})
    cand, cand_ref = _resolve(ctx, "candidate", cand_node if cand_node is not None else {})
    base, cand = _mapping(base), _mapping(cand)

    guard = (base_ref, cand_ref)
    if base_ref is not None or cand_ref is not None:
        if guard in ctx.active:
            return  # recursive reference already being compared
        ctx.active.add(guard)
    try:
        _compare_schema_level(ctx, section, path, method, subject, base, cand)
    finally:
        if base_ref is not None or cand_ref is not None:
            ctx.active.discard(guard)


def _compare_schema_level(
    ctx: _Context,
    section: str,
    path: str,
    method: str | None,
    subject: str,
    base: Mapping[str, Any],
    cand: Mapping[str, Any],
) -> None:
    if base.get("type") != cand.get("type"):
        _record(
            ctx, section, "type_changed", path, method, subject,
            f"type {base.get('type')!r} -> {cand.get('type')!r}",
        )
    _diff_enum(ctx, section, path, method, subject, base.get("enum"), cand.get("enum"))

    base_props = _mapping(base.get("properties"))
    cand_props = _mapping(cand.get("properties"))
    base_required = set(base.get("required") or [])
    cand_required = set(cand.get("required") or [])

    for name in sorted(set(base_props) - set(cand_props)):
        _record(ctx, section, "removed", path, method, f"{subject}.{name}", f"field {name} removed")
    for name in sorted(set(cand_props) - set(base_props)):
        kind = "required_added" if name in cand_required else "added"
        _record(ctx, section, kind, path, method, f"{subject}.{name}", f"field {name} {kind}")
    for name in sorted(set(base_props) & set(cand_props)):
        child = f"{subject}.{name}"
        was, now = name in base_required, name in cand_required
        if not was and now:
            _record(ctx, section, "became_required", path, method, child, f"field {name} became required")
        elif was and not now:
            _record(ctx, section, "became_optional", path, method, child, f"field {name} became optional")
        _diff_schema(ctx, section, path, method, child, base_props[name], cand_props[name])

    if "items" in base and "items" in cand:
        _diff_schema(ctx, section, path, method, f"{subject}[]",
                     base["items"], cand["items"])


def _diff_enum(
    ctx: _Context,
    section: str,
    path: str,
    method: str | None,
    subject: str,
    base_enum: Any,
    cand_enum: Any,
) -> None:
    if base_enum is None and cand_enum is None:
        return
    if base_enum is None:
        _record(ctx, section, "enum_added", path, method, subject, "enum added")
        return
    if cand_enum is None:
        _record(ctx, section, "enum_removed", path, method, subject, "enum removed")
        return
    before = {_canon(v): v for v in base_enum}
    after = {_canon(v): v for v in cand_enum}
    dropped = sorted(k for k in before if k not in after)
    gained = sorted(k for k in after if k not in before)
    if dropped:
        _record(ctx, section, "enum_narrowed", path, method, subject,
                "enum values removed: " + ", ".join(dropped))
    if gained:
        _record(ctx, section, "enum_widened", path, method, subject,
                "enum values added: " + ", ".join(gained))


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)
