"""Compare two OpenAPI 3.x documents and classify breaking API changes.

Pure standard library.  :func:`compare_openapi` takes the *base* and the
*candidate* OpenAPI documents, each a mapping as returned by
:func:`json.loads`, and returns an :class:`OpenApiDiffReport` with one
:class:`OpenApiChange` per difference in the supported subset:

- paths and HTTP methods;
- parameters (``in`` and ``name`` identify one; path-level parameters are
  merged under the operation's own);
- request bodies, their media types and their schema fields;
- response status codes, their media types and their schema properties.

Schemas are compared recursively through ``properties`` and ``items``.
Local ``$ref`` pointers (``#/components/...``) are resolved; a recursive
schema is compared once per pair of nodes.  Other schema keywords
(``allOf``, ``oneOf``, ``anyOf``, ``not``, ...) are not interpreted.  A
non-local ``$ref`` or a pointer that does not resolve raises
:class:`ValueError`; a document or schema that is not a mapping raises
:class:`TypeError`.

Classification
--------------
A change is *breaking* when a client written against the base document can
fail against the candidate.  Examples: a removed path, method or response
status; a parameter or request field that becomes required; a request body
that becomes required; a changed ``type``; an enum that loses a value or
that is added where there was none; a removed response property or a
response property that becomes optional; a removed media type.

Everything else is *non-breaking*: added paths, methods, optional parameters,
optional request fields, response properties and status codes; a parameter
or request field that becomes optional; a removed request field; an enum that
gains a value or loses its constraint altogether; a response property that
becomes required.

The same schema keyword can have a different effect on the request and the
response side, so the change kinds for request fields and response properties
are distinct (``request_field_*`` and ``response_property_*``).

Output
------
Changes are sorted by path, then HTTP method in :data:`HTTP_METHODS` order,
then location, field, kind and detail, so the result depends only on the
documents' contents and not on their key order.
:attr:`OpenApiDiffReport.has_breaking_changes` is the gate verdict.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi",
]

#: Severity labels used by :attr:`OpenApiChange.severity`.
BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Every change kind that can be reported, with whether it is breaking.
CHANGE_KINDS: dict[str, bool] = {
    # paths and methods
    "path_removed": True,
    "path_added": False,
    "method_removed": True,
    "method_added": False,
    # parameters
    "parameter_removed": False,
    "parameter_added": False,
    "required_parameter_added": True,
    "parameter_became_required": True,
    "parameter_became_optional": False,
    # request bodies and responses
    "request_body_added": False,
    "request_body_removed": False,
    "request_body_became_required": True,
    "request_body_became_optional": False,
    "response_added": False,
    "response_removed": True,
    "media_type_added": False,
    "media_type_removed": True,
    # request schema fields
    "request_field_added": False,
    "required_request_field_added": True,
    "request_field_removed": False,
    "request_field_became_required": True,
    "request_field_became_optional": False,
    # response schema properties
    "response_property_added": False,
    "response_property_removed": True,
    "response_property_became_required": False,
    "response_property_became_optional": True,
    # schema keywords, on either side
    "type_changed": True,
    "type_removed": False,
    "enum_added": True,
    "enum_value_removed": True,
    "enum_value_added": False,
    "enum_removed": False,
}


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and the candidate document.

    ``path`` is the URL path and ``method`` the lower-case HTTP method; both
    are empty for a change above the operation level.  ``location`` names
    where the change sits: ``parameter:<in>``, ``request_body``,
    ``response:<status>``, or empty for a path-level change.  ``field`` is the
    dotted name of a parameter, a schema property (``address.zip``) or an
    array item (``tags[]``); it is empty when the change is not about a
    field.  ``detail`` gives the values involved, as JSON text.
    """

    kind: str
    breaking: bool
    path: str = ""
    method: str = ""
    location: str = ""
    field: str = ""
    detail: str = ""

    @property
    def severity(self) -> str:
        """``"breaking"`` or ``"non-breaking"``."""
        return BREAKING if self.breaking else NON_BREAKING


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted changes between two documents and the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        """The changes classified as breaking, in report order."""
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """``True`` when at least one change is breaking."""
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready mapping of the verdict and the changes."""
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [
                {
                    "kind": change.kind,
                    "severity": change.severity,
                    "path": change.path,
                    "method": change.method,
                    "location": change.location,
                    "field": change.field,
                    "detail": change.detail,
                }
                for change in self.changes
            ],
        }


def compare_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and classify every difference."""
    if not isinstance(base, Mapping):
        raise TypeError("base must be a mapping, not " + type(base).__name__)
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping, not " + type(candidate).__name__)
    differ = _Differ(base, candidate)
    differ.compare_paths()
    changes = sorted(differ.changes, key=_sort_key)
    return OpenApiDiffReport(changes=tuple(changes))


def _sort_key(change: OpenApiChange) -> tuple[Any, ...]:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, len(HTTP_METHODS)),
        change.method,
        change.location,
        change.field,
        change.kind,
        change.detail,
    )


class _Differ:
    """Walks two documents and collects :class:`OpenApiChange` records."""

    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self.base_root = base
        self.cand_root = candidate
        self.changes: list[OpenApiChange] = []

    # -- helpers -----------------------------------------------------------

    def _add(self, kind: str, **where: str) -> None:
        self.changes.append(OpenApiChange(kind=kind, breaking=CHANGE_KINDS[kind], **where))

    def _deref(self, node: Any, root: Mapping[str, Any]) -> Any:
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"unsupported $ref {ref!r}: only local '#/...' pointers are resolved")
            if ref in seen:
                raise ValueError(f"$ref cycle through {ref!r}")
            seen.add(ref)
            target: Any = root
            for part in ref[2:].split("/"):
                part = part.replace("~1", "/").replace("~0", "~")
                if not isinstance(target, Mapping) or part not in target:
                    raise ValueError(f"$ref {ref!r} does not resolve")
                target = target[part]
            node = target
        return node

    def _mapping(self, node: Any, root: Mapping[str, Any]) -> Mapping[str, Any]:
        resolved = self._deref(node, root)
        return resolved if isinstance(resolved, Mapping) else {}

    def _paths(self, doc: Mapping[str, Any]) -> Mapping[str, Any]:
        paths = doc.get("paths")
        if paths is None:
            return {}
        if not isinstance(paths, Mapping):
            raise TypeError("'paths' must be a mapping")
        return paths

    # -- paths and methods -------------------------------------------------

    def compare_paths(self) -> None:
        base_paths = self._paths(self.base_root)
        cand_paths = self._paths(self.cand_root)
        for path in sorted(set(base_paths) | set(cand_paths), key=str):
            if path not in cand_paths:
                self._add("path_removed", path=path, detail=_json(sorted(_methods(base_paths[path]))))
                continue
            if path not in base_paths:
                self._add("path_added", path=path, detail=_json(sorted(_methods(cand_paths[path]))))
                continue
            base_item = self._mapping(base_paths[path], self.base_root)
            cand_item = self._mapping(cand_paths[path], self.cand_root)
            for method in HTTP_METHODS:
                in_base = method in base_item
                in_cand = method in cand_item
                if in_base and not in_cand:
                    self._add("method_removed", path=path, method=method)
                elif in_cand and not in_base:
                    self._add("method_added", path=path, method=method)
                elif in_base and in_cand:
                    self._compare_operation(
                        path,
                        method,
                        self._mapping(base_item[method], self.base_root),
                        self._mapping(cand_item[method], self.cand_root),
                    )

    def _compare_operation(
        self, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
    ) -> None:
        base_params = self._parameters(path, base_op, self.base_root)
        cand_params = self._parameters(path, cand_op, self.cand_root)
        for key in sorted(set(base_params) | set(cand_params)):
            location, name = key
            where = {
                "path": path,
                "method": method,
                "location": f"parameter:{location}",
                "field": name,
            }
            if key not in cand_params:
                self._add("parameter_removed", **where)
            elif key not in base_params:
                kind = "required_parameter_added" if cand_params[key][0] else "parameter_added"
                self._add(kind, **where)
            else:
                base_required, base_schema = base_params[key]
                cand_required, cand_schema = cand_params[key]
                if cand_required and not base_required:
                    self._add("parameter_became_required", **where)
                elif base_required and not cand_required:
                    self._add("parameter_became_optional", **where)
                self._compare_schema(
                    base_schema,
                    cand_schema,
                    side="request",
                    path=path,
                    method=method,
                    location=f"parameter:{location}",
                    prefix=name,
                )

        self._compare_request_body(path, method, base_op, cand_op)
        self._compare_responses(path, method, base_op, cand_op)

    def _parameters(
        self, path: str, operation: Mapping[str, Any], root: Mapping[str, Any]
    ) -> dict[tuple[str, str], tuple[bool, Any]]:
        """Map ``(in, name)`` to ``(required, schema)`` for one operation.

        Path-level parameters are merged under the operation's own.
        """
        params: dict[tuple[str, str], tuple[bool, Any]] = {}
        path_item = self._path_item_for(path, root)
        for source in (path_item.get("parameters") or [], operation.get("parameters") or []):
            if not isinstance(source, list):
                continue
            for raw in source:
                param = self._mapping(raw, root)
                location = param.get("in")
                name = param.get("name")
                if not isinstance(location, str) or not isinstance(name, str):
                    continue
                required = location == "path" or param.get("required") is True
                schema = param.get("schema")
                params[(location, name)] = (required, schema)
        return params

    def _path_item_for(self, path: str, root: Mapping[str, Any]) -> Mapping[str, Any]:
        return self._mapping(self._paths(root).get(path), root)

    def _compare_request_body(
        self, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
    ) -> None:
        base_body = self._request_body(base_op, self.base_root)
        cand_body = self._request_body(cand_op, self.cand_root)
        where = {"path": path, "method": method, "location": "request_body"}
        if base_body is None and cand_body is None:
            return
        if base_body is None:
            required = cand_body.get("required") is True
            self._add("request_body_added", **where, detail=_json({"required": required}))
            return
        if cand_body is None:
            self._add("request_body_removed", **where)
            return
        base_required = base_body.get("required") is True
        cand_required = cand_body.get("required") is True
        if cand_required and not base_required:
            self._add("request_body_became_required", **where)
        elif base_required and not cand_required:
            self._add("request_body_became_optional", **where)
        self._compare_content(base_body, cand_body, side="request", path=path, method=method, location="request_body")

    def _request_body(self, operation: Mapping[str, Any], root: Mapping[str, Any]) -> Mapping[str, Any] | None:
        if operation.get("requestBody") is None:
            return None
        return self._mapping(operation["requestBody"], root)

    def _compare_responses(
        self, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
    ) -> None:
        base_resp = self._responses(base_op, self.base_root)
        cand_resp = self._responses(cand_op, self.cand_root)
        for status in sorted(set(base_resp) | set(cand_resp)):
            where = {"path": path, "method": method, "location": f"response:{status}"}
            if status not in cand_resp:
                self._add("response_removed", **where)
            elif status not in base_resp:
                self._add("response_added", **where)
            else:
                self._compare_content(
                    base_resp[status], cand_resp[status], side="response",
                    path=path, method=method, location=f"response:{status}",
                )

    def _responses(self, operation: Mapping[str, Any], root: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        responses = operation.get("responses")
        if not isinstance(responses, Mapping):
            return {}
        return {str(status): self._mapping(resp, root) for status, resp in responses.items()}

    def _compare_content(
        self,
        base_obj: Mapping[str, Any],
        cand_obj: Mapping[str, Any],
        *,
        side: str,
        path: str,
        method: str,
        location: str,
    ) -> None:
        base_content = self._content(base_obj, self.base_root)
        cand_content = self._content(cand_obj, self.cand_root)
        for media in sorted(set(base_content) | set(cand_content)):
            where = {"path": path, "method": method, "location": location, "detail": _json(media)}
            if media not in cand_content:
                self._add("media_type_removed", **where)
            elif media not in base_content:
                self._add("media_type_added", **where)
            else:
                self._compare_schema(
                    base_content[media].get("schema"),
                    cand_content[media].get("schema"),
                    side=side,
                    path=path,
                    method=method,
                    location=location,
                    prefix="",
                )

    def _content(self, obj: Mapping[str, Any], root: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        content = obj.get("content")
        if not isinstance(content, Mapping):
            return {}
        return {str(media): self._mapping(value, root) for media, value in content.items()}

    # -- schemas -----------------------------------------------------------

    def _compare_schema(
        self,
        base: Any,
        cand: Any,
        *,
        side: str,
        path: str,
        method: str,
        location: str,
        prefix: str,
        _stack: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        base_schema = self._mapping(base, self.base_root)
        cand_schema = self._mapping(cand, self.cand_root)
        pair = (id(base_schema), id(cand_schema))
        if pair in _stack:
            return
        _stack = _stack | {pair}
        where = {"path": path, "method": method, "location": location, "field": prefix}

        base_type = base_schema.get("type")
        cand_type = cand_schema.get("type")
        if base_type != cand_type:
            if base_type is None:
                self._add("type_changed", **where, detail=_json({"from": None, "to": cand_type}))
            elif cand_type is None:
                self._add("type_removed", **where, detail=_json({"from": base_type, "to": None}))
            else:
                self._add("type_changed", **where, detail=_json({"from": base_type, "to": cand_type}))

        self._compare_enum(base_schema.get("enum"), cand_schema.get("enum"), where)

        base_props = _props(base_schema)
        cand_props = _props(cand_schema)
        base_required = _required(base_schema)
        cand_required = _required(cand_schema)
        for name in sorted(set(base_props) | set(cand_props)):
            field = f"{prefix}.{name}" if prefix else name
            field_where = {**where, "field": field}
            if name not in cand_props:
                kind = "response_property_removed" if side == "response" else "request_field_removed"
                self._add(kind, **field_where)
                continue
            if name not in base_props:
                if side == "response":
                    self._add("response_property_added", **field_where)
                elif name in cand_required:
                    self._add("required_request_field_added", **field_where)
                else:
                    self._add("request_field_added", **field_where)
            else:
                base_is_required = name in base_required
                cand_is_required = name in cand_required
                if side == "request":
                    if cand_is_required and not base_is_required:
                        self._add("request_field_became_required", **field_where)
                    elif base_is_required and not cand_is_required:
                        self._add("request_field_became_optional", **field_where)
                else:
                    if cand_is_required and not base_is_required:
                        self._add("response_property_became_required", **field_where)
                    elif base_is_required and not cand_is_required:
                        self._add("response_property_became_optional", **field_where)
            if name in base_props and name in cand_props:
                self._compare_schema(
                    base_props[name], cand_props[name],
                    side=side, path=path, method=method, location=location, prefix=field,
                    _stack=_stack,
                )

        if "items" in base_schema or "items" in cand_schema:
            self._compare_schema(
                base_schema.get("items"), cand_schema.get("items"),
                side=side, path=path, method=method, location=location,
                prefix=f"{prefix}[]", _stack=_stack,
            )

    def _compare_enum(self, base_enum: Any, cand_enum: Any, where: Mapping[str, str]) -> None:
        if base_enum is None and cand_enum is None:
            return
        if cand_enum is None:
            self._add("enum_removed", **where, detail=_json({"removed": _as_list(base_enum)}))
            return
        if base_enum is None:
            self._add("enum_added", **where, detail=_json({"values": _as_list(cand_enum)}))
            return
        base_values = _as_list(base_enum)
        cand_values = _as_list(cand_enum)
        for value in base_values:
            if value not in cand_values:
                self._add("enum_value_removed", **where, detail=_json(value))
        for value in cand_values:
            if value not in base_values:
                self._add("enum_value_added", **where, detail=_json(value))


def _methods(item: Any) -> list[str]:
    if not isinstance(item, Mapping):
        return []
    return [method for method in HTTP_METHODS if method in item]


def _props(schema: Mapping[str, Any]) -> Mapping[str, Any]:
    props = schema.get("properties")
    return props if isinstance(props, Mapping) else {}


def _required(schema: Mapping[str, Any]) -> set[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {name for name in required if isinstance(name, str)}


def _as_list(values: Any) -> list[Any]:
    return list(values) if isinstance(values, list) else [values]


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)
