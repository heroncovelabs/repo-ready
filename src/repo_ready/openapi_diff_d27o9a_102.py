"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes the *base* and the
*candidate* document (mappings, as returned by :func:`json.loads`) and returns
a :class:`ComparisonReport`.  The report holds one :class:`ChangeRecord` per
difference, sorted deterministically by path, method, location, kind and
detail, and a ``has_breaking_changes`` gate verdict.

Covered subset of the specification:

- ``paths`` (keys) and HTTP methods under each path;
- parameters (identified by ``in`` and ``name``; path-level parameters are
  merged with the operation's own, the operation's winning);
- ``requestBody`` (presence, ``required`` flag and per-media-type schema);
- ``responses`` status codes and per-media-type schemas;
- schemas: ``type``, ``enum``, ``properties`` (recursively), ``required``
  and ``items`` (recursively).  Local ``$ref`` pointers are resolved.

Classification (``breaking`` or ``non-breaking``):

Breaking
    removed path, removed method, removed response status code, newly required
    parameter, parameter or request body that became required, request field
    that became required, response property that was removed or became
    optional, changed ``type``, enum added to a schema that had none, enum that
    lost values (narrowed).  The enum rules apply to requests and responses.

Non-breaking
    added path, method, response status code or optional parameter; removed
    or optional request parameter, request body or request field; parameter,
    request body or request field that became optional; response property
    added or became required; enum removed or gained values (widened).

Changes to ``info``, ``servers``, ``security``, descriptions and other
unlisted keywords are ignored.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "BREAKING",
    "NON_BREAKING",
    "HTTP_METHODS",
    "ChangeRecord",
    "ComparisonReport",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")

_MAX_REF_HOPS = 32


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document."""

    kind: str
    severity: str
    path: str
    method: str
    location: str
    detail: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "path": self.path,
            "method": self.method,
            "location": self.location,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ComparisonReport:
    """Sorted change records plus the boolean gate verdict."""

    changes: tuple[ChangeRecord, ...] = field(default_factory=tuple)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def compare_openapi(base: object, candidate: object) -> ComparisonReport:
    """Diff ``candidate`` against ``base`` and classify every change."""
    base_doc = _document(base, "base")
    cand_doc = _document(candidate, "candidate")
    differ = _Differ(base_doc, cand_doc)
    differ.compare_paths()
    changes = sorted(
        differ.changes,
        key=lambda c: (c.path, c.method, c.location, c.kind, c.detail),
    )
    return ComparisonReport(changes=tuple(changes))


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _document(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} document must be a mapping, got {type(value).__name__}")
    return value


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _enum_key(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _pointer_lookup(doc: Mapping, ref: str) -> object:
    if not ref.startswith("#"):
        raise ValueError(f"only local $ref pointers are supported: {ref!r}")
    node: object = doc
    for raw in ref[1:].split("/")[1:]:
        token = raw.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            raise ValueError(f"unresolvable $ref: {ref!r}")
        node = node[token]
    return node


def _resolve(doc: Mapping, node: object) -> tuple[Mapping, str | None]:
    """Follow ``$ref`` chains; return the target mapping and the last ref used."""
    last_ref: str | None = None
    hops = 0
    while isinstance(node, Mapping) and "$ref" in node:
        hops += 1
        if hops > _MAX_REF_HOPS:
            raise ValueError("$ref chain is too long or cyclic")
        last_ref = node["$ref"]
        node = _pointer_lookup(doc, last_ref)
    return _mapping(node), last_ref


def _is_required_param(param: Mapping) -> bool:
    if param.get("in") == "path":
        return True
    return param.get("required") is True


class _Differ:
    def __init__(self, base: Mapping, cand: Mapping) -> None:
        self.base = base
        self.cand = cand
        self.changes: list[ChangeRecord] = []

    def _add(
        self,
        kind: str,
        severity: str,
        path: str = "",
        method: str = "",
        location: str = "",
        detail: str = "",
    ) -> None:
        self.changes.append(
            ChangeRecord(kind, severity, path, method, location, detail)
        )

    # -- paths and operations ------------------------------------------------

    def compare_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        cand_paths = _mapping(self.cand.get("paths"))
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self._add("path_removed", BREAKING, path, detail="path removed")
                continue
            if path not in base_paths:
                self._add("path_added", NON_BREAKING, path, detail="path added")
                continue
            self._compare_path_item(path, _mapping(base_paths[path]), _mapping(cand_paths[path]))

    def _compare_path_item(self, path: str, base_item: Mapping, cand_item: Mapping) -> None:
        base_ops = {m: _mapping(base_item[m]) for m in HTTP_METHODS if m in base_item}
        cand_ops = {m: _mapping(cand_item[m]) for m in HTTP_METHODS if m in cand_item}
        for method in sorted(set(base_ops) | set(cand_ops)):
            if method not in cand_ops:
                self._add("operation_removed", BREAKING, path, method, detail="method removed")
            elif method not in base_ops:
                self._add("operation_added", NON_BREAKING, path, method, detail="method added")
            else:
                self._compare_operation(
                    path,
                    method,
                    _effective_parameters(self.base, base_item, base_ops[method]),
                    _effective_parameters(self.cand, cand_item, cand_ops[method]),
                    base_ops[method],
                    cand_ops[method],
                )

    def _compare_operation(
        self,
        path: str,
        method: str,
        base_params: Mapping,
        cand_params: Mapping,
        base_op: Mapping,
        cand_op: Mapping,
    ) -> None:
        self._compare_parameters(path, method, base_params, cand_params)
        self._compare_request_body(path, method, base_op, cand_op)
        self._compare_responses(path, method, base_op, cand_op)

    # -- parameters ----------------------------------------------------------

    def _compare_parameters(self, path: str, method: str, base: Mapping, cand: Mapping) -> None:
        for key in sorted(set(base) | set(cand)):
            loc_in, name = key
            location = f"parameters[{loc_in}:{name}]"
            if key not in cand:
                self._add("parameter_removed", NON_BREAKING, path, method, location, "parameter removed")
                continue
            if key not in base:
                if _is_required_param(cand[key]):
                    self._add("parameter_added_required", BREAKING, path, method, location, "required parameter added")
                else:
                    self._add("parameter_added", NON_BREAKING, path, method, location, "optional parameter added")
                continue
            was_req = _is_required_param(base[key])
            now_req = _is_required_param(cand[key])
            if not was_req and now_req:
                self._add("parameter_became_required", BREAKING, path, method, location, "parameter became required")
            elif was_req and not now_req:
                self._add("parameter_became_optional", NON_BREAKING, path, method, location, "parameter became optional")
            self._compare_schema(
                _schema_of(base[key]),
                _schema_of(cand[key]),
                path,
                method,
                f"{location}.schema",
                _Stack(),
                _Stack(),
                request=True,
            )

    # -- request body --------------------------------------------------------

    def _compare_request_body(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        location = "requestBody"
        base_body = _body(self.base, base_op)
        cand_body = _body(self.cand, cand_op)
        if base_body is None and cand_body is None:
            return
        if base_body is None:
            if _is_required_body(cand_body):
                self._add("request_body_added_required", BREAKING, path, method, location, "required request body added")
            else:
                self._add("request_body_added", NON_BREAKING, path, method, location, "optional request body added")
            return
        if cand_body is None:
            self._add("request_body_removed", NON_BREAKING, path, method, location, "request body removed")
            return
        was_req = _is_required_body(base_body)
        now_req = _is_required_body(cand_body)
        if not was_req and now_req:
            self._add("request_body_became_required", BREAKING, path, method, location, "request body became required")
        elif was_req and not now_req:
            self._add("request_body_became_optional", NON_BREAKING, path, method, location, "request body became optional")
        self._compare_content(path, method, location, base_body, cand_body, request=True)

    # -- responses -----------------------------------------------------------

    def _compare_responses(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        base_resps = _mapping(base_op.get("responses"))
        cand_resps = _mapping(cand_op.get("responses"))
        for code in sorted(set(base_resps) | set(cand_resps), key=str):
            location = f"responses[{code}]"
            if code not in cand_resps:
                self._add("status_code_removed", BREAKING, path, method, location, "response status code removed")
                continue
            if code not in base_resps:
                self._add("status_code_added", NON_BREAKING, path, method, location, "response status code added")
                continue
            base_resp, _ = _resolve(self.base, base_resps[code])
            cand_resp, _ = _resolve(self.cand, cand_resps[code])
            self._compare_content(path, method, location, base_resp, cand_resp, request=False)

    # -- media types and schemas --------------------------------------------

    def _compare_content(
        self,
        path: str,
        method: str,
        location: str,
        base_node: Mapping,
        cand_node: Mapping,
        request: bool,
    ) -> None:
        base_content = _mapping(base_node.get("content"))
        cand_content = _mapping(cand_node.get("content"))
        for media in sorted(set(base_content) | set(cand_content)):
            loc = f"{location}.content[{media}]"
            if media not in cand_content:
                self._add("media_type_removed", BREAKING, path, method, loc, "media type removed")
                continue
            if media not in base_content:
                self._add("media_type_added", NON_BREAKING, path, method, loc, "media type added")
                continue
            self._compare_schema(
                _schema_of(base_content[media]),
                _schema_of(cand_content[media]),
                path,
                method,
                f"{loc}.schema",
                _Stack(),
                _Stack(),
                request=request,
            )

    def _compare_schema(
        self,
        base_raw: object,
        cand_raw: object,
        path: str,
        method: str,
        location: str,
        base_stack: _Stack,
        cand_stack: _Stack,
        request: bool,
    ) -> None:
        base, base_ref = _resolve(self.base, base_raw)
        cand, cand_ref = _resolve(self.cand, cand_raw)
        # Recursive schemas: stop when a reference repeats on either side.
        if (base_ref is not None and base_ref in base_stack) or (
            cand_ref is not None and cand_ref in cand_stack
        ):
            return
        base_stack = base_stack.push(base_ref)
        cand_stack = cand_stack.push(cand_ref)

        def add(kind: str, severity: str, loc: str, detail: str) -> None:
            self._add(kind, severity, path, method, loc, detail)

        if "type" in base and "type" in cand and base["type"] != cand["type"]:
            add("type_changed", BREAKING, location, f"type {base['type']!r} -> {cand['type']!r}")
            return
        self._compare_enum(base, cand, location, add)

        base_props = _mapping(base.get("properties"))
        cand_props = _mapping(cand.get("properties"))
        base_req = set(base.get("required") or [])
        cand_req = set(cand.get("required") or [])
        for name in sorted(set(base_props) | set(cand_props)):
            loc = f"{location}.properties.{name}"
            if name not in cand_props:
                if request:
                    add("property_removed", NON_BREAKING, loc, "request field removed")
                else:
                    add("property_removed", BREAKING, loc, "response property removed")
                continue
            if name not in base_props:
                if request:
                    if name in cand_req:
                        add("property_added_required", BREAKING, loc, "required request field added")
                    else:
                        add("property_added", NON_BREAKING, loc, "optional request field added")
                else:
                    add("property_added", NON_BREAKING, loc, "response property added")
                continue
            was_req = name in base_req
            now_req = name in cand_req
            if request:
                if not was_req and now_req:
                    add("property_became_required", BREAKING, loc, "request field became required")
                elif was_req and not now_req:
                    add("property_became_optional", NON_BREAKING, loc, "request field became optional")
            else:
                if was_req and not now_req:
                    add("property_became_optional", BREAKING, loc, "response property became optional")
                elif not was_req and now_req:
                    add("property_became_required", NON_BREAKING, loc, "response property became required")
            self._compare_schema(
                base_props[name], cand_props[name], path, method, loc, base_stack, cand_stack, request
            )

        if "items" in base and "items" in cand:
            self._compare_schema(
                base["items"], cand["items"], path, method, f"{location}.items",
                base_stack, cand_stack, request,
            )

    def _compare_enum(self, base: Mapping, cand: Mapping, location: str, add: Any) -> None:
        base_enum = base.get("enum")
        cand_enum = cand.get("enum")
        if base_enum is None and cand_enum is None:
            return
        if base_enum is None:
            add("enum_added", BREAKING, location, f"enum added: {_values(cand_enum)}")
            return
        if cand_enum is None:
            add("enum_removed", NON_BREAKING, location, "enum removed")
            return
        base_keys = {_enum_key(v) for v in base_enum}
        cand_keys = {_enum_key(v) for v in cand_enum}
        lost = sorted(base_keys - cand_keys)
        gained = sorted(cand_keys - base_keys)
        if lost:
            add("enum_narrowed", BREAKING, location, f"enum values removed: {', '.join(lost)}")
        if gained:
            add("enum_widened", NON_BREAKING, location, f"enum values added: {', '.join(gained)}")


class _Stack(tuple):
    """Immutable stack of ``$ref`` strings followed along one side."""

    def push(self, ref: str | None) -> "_Stack":
        return _Stack(self + ((ref,) if ref is not None else ()))


def _values(enum: object) -> str:
    return ", ".join(sorted(_enum_key(v) for v in (enum or [])))


def _effective_parameters(doc: Mapping, item: Mapping, op: Mapping) -> dict[tuple[str, str], Mapping]:
    """Path-level parameters overridden by operation-level ones, keyed by (in, name)."""
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (item.get("parameters") or [], op.get("parameters") or []):
        for raw in source:
            param, _ = _resolve(doc, raw)
            if "name" not in param or "in" not in param:
                continue
            merged[(str(param["in"]), str(param["name"]))] = param
    return merged


def _schema_of(media_or_param: object) -> object:
    node = _mapping(media_or_param)
    return node.get("schema", {}) if "schema" in node else {}


def _body(doc: Mapping, op: Mapping) -> Mapping | None:
    if "requestBody" not in op:
        return None
    body, _ = _resolve(doc, op["requestBody"])
    return body


def _is_required_body(body: Mapping | None) -> bool:
    return bool(body) and body.get("required") is True
