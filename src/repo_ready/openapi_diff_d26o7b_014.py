"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` takes a base and a candidate
document (mappings, or the JSON text of one) and returns an
:class:`OpenApiDiffReport`: every change found, each classified by a
:class:`ChangeRecord`, sorted deterministically, plus the boolean gate
verdict :attr:`OpenApiDiffReport.has_breaking_changes`.

Compared, for every path and HTTP method present on either side:

- paths and operations (added or removed);
- parameters, keyed by ``in`` and ``name``, with path-level parameters
  merged into each operation (added, removed, required flag, schema);
- request bodies and their media types (added, removed, required flag,
  schema);
- response status codes and their media types (added, removed, schema).

Schemas are compared recursively through ``properties`` and ``items``:
types, ``enum`` values, required fields, and nested fields.  Local
``$ref`` pointers (``#/...``) are resolved on each side.  Other schema
keywords (``format``, ``pattern``, ``allOf`` and so on) are not compared.

Classification (``breaking`` is the value of the record's ``kind``):

Breaking
    ``path_removed``, ``operation_removed``, ``status_code_removed``,
    ``media_type_removed``, ``parameter_removed``,
    ``parameter_added_required``, ``parameter_became_required``,
    ``request_body_added_required``, ``request_body_removed``,
    ``request_body_became_required``, ``request_field_added_required``,
    ``request_field_removed``, ``request_field_became_required``,
    ``response_field_removed``, ``response_field_became_optional``,
    ``enum_narrowed``, ``enum_added`` (an enum on a value that had none),
    ``type_changed``.
Non-breaking
    ``path_added``, ``operation_added``, ``status_code_added``,
    ``media_type_added``, ``parameter_added_optional``,
    ``parameter_became_optional``, ``request_body_added_optional``,
    ``request_body_became_optional``, ``request_field_added_optional``,
    ``request_field_became_required``, ``request_field_became_optional``,
    ``response_field_added``, ``response_field_became_required``,
    ``enum_widened``, ``enum_removed`` (the enum was dropped altogether).

Enums are narrowing breaking changes on requests and on responses alike.
A removed request field is breaking because clients that still send it may
be rejected; a removed parameter is breaking for the same reason.

Each change's ``target`` names the parameter, media type or field it
concerns; nested fields are written ``address.zip``, array items ``tags[]``.
Changes are sorted by path, method, location, target, kind and detail, so
the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "KIND_BREAKING",
    "ChangeRecord",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Every change kind and whether it breaks existing clients.
KIND_BREAKING: dict[str, bool] = {
    "path_added": False,
    "path_removed": True,
    "operation_added": False,
    "operation_removed": True,
    "status_code_added": False,
    "status_code_removed": True,
    "media_type_added": False,
    "media_type_removed": True,
    "parameter_added_optional": False,
    "parameter_added_required": True,
    "parameter_removed": True,
    "parameter_became_optional": False,
    "parameter_became_required": True,
    "request_body_added_optional": False,
    "request_body_added_required": True,
    "request_body_removed": True,
    "request_body_became_optional": False,
    "request_body_became_required": True,
    "request_field_added_optional": False,
    "request_field_added_required": True,
    "request_field_removed": True,
    "request_field_became_optional": False,
    "request_field_became_required": True,
    "response_field_added": False,
    "response_field_removed": True,
    "response_field_became_required": False,
    "response_field_became_optional": True,
    "enum_narrowed": True,
    "enum_widened": False,
    "enum_added": True,
    "enum_removed": False,
    "type_changed": True,
}

#: Kinds of change, in definition order.
CHANGE_KINDS = tuple(KIND_BREAKING)

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_MAX_REF_HOPS = 32


@dataclass(frozen=True)
class ChangeRecord:
    """One change between the base and the candidate document.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` is ``parameter:<in>``, ``requestBody``, ``response:<code>`` or
    ``None``.  ``target`` is the parameter name, media type or field path, or
    ``None``.  ``detail`` is a short human-readable description.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str | None
    target: str | None
    detail: str

    def sort_key(self) -> tuple[str, str, str, str, str, str]:
        return (
            self.path,
            self.method or "",
            self.location or "",
            self.target or "",
            self.kind,
            self.detail,
        )


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The changes between two documents, sorted, with the gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def diff_openapi(base: Any, candidate: Any) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and classify every change.

    Each document is a mapping or a JSON string.  Raises :class:`TypeError`
    for any other type and :class:`ValueError` for malformed JSON, a
    non-mapping ``paths`` or an unresolvable local ``$ref``.
    """
    base_doc = _load_document(base, "base")
    cand_doc = _load_document(candidate, "candidate")
    differ = _Differ(base_doc, cand_doc)
    differ.run()
    changes = tuple(sorted(differ.changes, key=ChangeRecord.sort_key))
    return OpenApiDiffReport(changes=changes)


def _load_document(value: Any, label: str) -> Mapping[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label} document is not valid JSON: {exc}") from exc
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} document must be a mapping or JSON text, not {type(value).__name__}")
    return value


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _resolve(doc: Mapping[str, Any], obj: Any) -> Any:
    """Follow local ``$ref`` pointers in ``obj`` against ``doc``."""
    hops = 0
    while isinstance(obj, Mapping) and "$ref" in obj:
        ref = obj["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"unsupported $ref {ref!r}; only local '#/' references are resolved")
        node: Any = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or part not in node:
                raise ValueError(f"unresolvable $ref {ref!r}")
            node = node[part]
        obj = node
        hops += 1
        if hops > _MAX_REF_HOPS:
            raise ValueError(f"$ref chain longer than {_MAX_REF_HOPS} at {ref!r}")
    return obj


def _norm_type(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(sorted(str(item) for item in value))
    return value


def _enum_keys(values: list[Any]) -> dict[str, Any]:
    """Map each enum value to a canonical JSON key, so unhashable values compare."""
    return {json.dumps(value, sort_keys=True): value for value in values}


def _is_required_param(param: Mapping[str, Any]) -> bool:
    return param.get("in") == "path" or param.get("required") is True


def _join_target(prefix: str | None, field_path: str) -> str | None:
    if not field_path:
        return prefix
    if prefix is None:
        return field_path
    return f"{prefix}:{field_path}"


class _Differ:
    def __init__(self, base: Mapping[str, Any], cand: Mapping[str, Any]) -> None:
        self.base = base
        self.cand = cand
        self.changes: list[ChangeRecord] = []
        self._schema_stack: set[tuple[int, int]] = set()

    # -- recording -----------------------------------------------------

    def _emit(
        self,
        kind: str,
        path: str,
        method: str | None = None,
        location: str | None = None,
        target: str | None = None,
        detail: str = "",
    ) -> None:
        self.changes.append(
            ChangeRecord(
                kind=kind,
                breaking=KIND_BREAKING[kind],
                path=path,
                method=method,
                location=location,
                target=target,
                detail=detail,
            )
        )

    # -- paths and operations -------------------------------------------

    def run(self) -> None:
        base_paths = self._paths(self.base)
        cand_paths = self._paths(self.cand)
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self._emit("path_removed", path, detail="path removed")
                continue
            if path not in base_paths:
                self._emit("path_added", path, detail="path added")
                continue
            base_item = _as_mapping(_resolve(self.base, base_paths[path]))
            cand_item = _as_mapping(_resolve(self.cand, cand_paths[path]))
            for method in HTTP_METHODS:
                in_base = method in base_item
                in_cand = method in cand_item
                if in_base and not in_cand:
                    self._emit("operation_removed", path, method, detail="operation removed")
                elif in_cand and not in_base:
                    self._emit("operation_added", path, method, detail="operation added")
                elif in_base and in_cand:
                    self._diff_operation(
                        path,
                        method,
                        base_item,
                        cand_item,
                        _as_mapping(_resolve(self.base, base_item[method])),
                        _as_mapping(_resolve(self.cand, cand_item[method])),
                    )

    @staticmethod
    def _paths(doc: Mapping[str, Any]) -> Mapping[str, Any]:
        paths = doc.get("paths")
        if paths is None:
            return {}
        if not isinstance(paths, Mapping):
            raise ValueError("'paths' must be a mapping")
        return paths

    def _diff_operation(
        self,
        path: str,
        method: str,
        base_item: Mapping[str, Any],
        cand_item: Mapping[str, Any],
        base_op: Mapping[str, Any],
        cand_op: Mapping[str, Any],
    ) -> None:
        self._diff_parameters(
            path,
            method,
            self._effective_params(self.base, base_item, base_op),
            self._effective_params(self.cand, cand_item, cand_op),
        )
        self._diff_request_body(path, method, base_op, cand_op)
        self._diff_responses(path, method, base_op, cand_op)

    def _effective_params(
        self, doc: Mapping[str, Any], item: Mapping[str, Any], op: Mapping[str, Any]
    ) -> dict[tuple[Any, Any], Mapping[str, Any]]:
        params: dict[tuple[Any, Any], Mapping[str, Any]] = {}
        raw = list(item.get("parameters") or []) + list(op.get("parameters") or [])
        for entry in raw:
            param = _as_mapping(_resolve(doc, entry))
            params[(param.get("in"), param.get("name"))] = param
        return params

    # -- parameters -----------------------------------------------------

    def _diff_parameters(
        self,
        path: str,
        method: str,
        base_params: Mapping[tuple[Any, Any], Mapping[str, Any]],
        cand_params: Mapping[tuple[Any, Any], Mapping[str, Any]],
    ) -> None:
        keys = sorted(set(base_params) | set(cand_params), key=lambda k: (str(k[0]), str(k[1])))
        for key in keys:
            location_in, name = key
            location = f"parameter:{location_in}"
            base_param = base_params.get(key)
            cand_param = cand_params.get(key)
            if base_param is None:
                kind = "parameter_added_required" if _is_required_param(cand_param) else "parameter_added_optional"
                self._emit(kind, path, method, location, str(name), f"{location_in} parameter {name!r} added")
                continue
            if cand_param is None:
                self._emit("parameter_removed", path, method, location, str(name), f"{location_in} parameter {name!r} removed")
                continue
            base_req = _is_required_param(base_param)
            cand_req = _is_required_param(cand_param)
            if not base_req and cand_req:
                self._emit("parameter_became_required", path, method, location, str(name), "parameter became required")
            elif base_req and not cand_req:
                self._emit("parameter_became_optional", path, method, location, str(name), "parameter became optional")
            self._diff_schema(
                base_param.get("schema"),
                cand_param.get("schema"),
                "request",
                path,
                method,
                location,
                str(name),
                "",
            )

    # -- request bodies and responses -------------------------------------

    def _diff_request_body(
        self, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
    ) -> None:
        base_body = self._request_body(self.base, base_op)
        cand_body = self._request_body(self.cand, cand_op)
        location = "requestBody"
        if base_body is None and cand_body is None:
            return
        if base_body is None:
            kind = "request_body_added_required" if cand_body.get("required") is True else "request_body_added_optional"
            self._emit(kind, path, method, location, detail="request body added")
            return
        if cand_body is None:
            self._emit("request_body_removed", path, method, location, detail="request body removed")
            return
        base_req = base_body.get("required") is True
        cand_req = cand_body.get("required") is True
        if not base_req and cand_req:
            self._emit("request_body_became_required", path, method, location, detail="request body became required")
        elif base_req and not cand_req:
            self._emit("request_body_became_optional", path, method, location, detail="request body became optional")
        self._diff_content(path, method, location, base_body, cand_body, "request")

    def _request_body(self, doc: Mapping[str, Any], op: Mapping[str, Any]) -> Mapping[str, Any] | None:
        raw = _resolve(doc, op.get("requestBody"))
        return None if raw is None else _as_mapping(raw)

    def _diff_responses(
        self, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
    ) -> None:
        base_responses = self._responses(self.base, base_op)
        cand_responses = self._responses(self.cand, cand_op)
        for code in sorted(set(base_responses) | set(cand_responses)):
            location = f"response:{code}"
            if code not in cand_responses:
                self._emit("status_code_removed", path, method, location, detail=f"status code {code} removed")
                continue
            if code not in base_responses:
                self._emit("status_code_added", path, method, location, detail=f"status code {code} added")
                continue
            self._diff_content(
                path, method, location, base_responses[code], cand_responses[code], "response"
            )

    def _responses(self, doc: Mapping[str, Any], op: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        raw = _as_mapping(op.get("responses"))
        return {str(code): _as_mapping(_resolve(doc, resp)) for code, resp in raw.items()}

    def _diff_content(
        self,
        path: str,
        method: str,
        location: str,
        base_obj: Mapping[str, Any],
        cand_obj: Mapping[str, Any],
        direction: str,
    ) -> None:
        base_content = _as_mapping(base_obj.get("content"))
        cand_content = _as_mapping(cand_obj.get("content"))
        for media in sorted(set(base_content) | set(cand_content)):
            if media not in cand_content:
                self._emit("media_type_removed", path, method, location, media, f"media type {media} removed")
                continue
            if media not in base_content:
                self._emit("media_type_added", path, method, location, media, f"media type {media} added")
                continue
            self._diff_schema(
                _as_mapping(_resolve(self.base, base_content[media])).get("schema"),
                _as_mapping(_resolve(self.cand, cand_content[media])).get("schema"),
                direction,
                path,
                method,
                location,
                media,
                "",
            )

    # -- schemas ----------------------------------------------------------

    def _diff_schema(
        self,
        base_schema: Any,
        cand_schema: Any,
        direction: str,
        path: str,
        method: str | None,
        location: str | None,
        prefix: str | None,
        field_path: str,
    ) -> None:
        base = _as_mapping(_resolve(self.base, base_schema))
        cand = _as_mapping(_resolve(self.cand, cand_schema))
        # Guard against recursive schemas: each pair of nodes is compared once per branch.
        pair = (id(base), id(cand))
        if pair in self._schema_stack:
            return
        self._schema_stack.add(pair)
        try:
            self._diff_schema_node(base, cand, direction, path, method, location, prefix, field_path)
        finally:
            self._schema_stack.discard(pair)

    def _diff_schema_node(
        self,
        base: Mapping[str, Any],
        cand: Mapping[str, Any],
        direction: str,
        path: str,
        method: str | None,
        location: str | None,
        prefix: str | None,
        field_path: str,
    ) -> None:
        target = _join_target(prefix, field_path)

        base_type = _norm_type(base.get("type"))
        cand_type = _norm_type(cand.get("type"))
        if base_type != cand_type:
            self._emit(
                "type_changed",
                path,
                method,
                location,
                target,
                f"type {json.dumps(base_type)} -> {json.dumps(cand_type)}",
            )

        self._diff_enum(base, cand, path, method, location, target)

        base_props = _as_mapping(base.get("properties"))
        cand_props = _as_mapping(cand.get("properties"))
        base_required = set(base.get("required") or [])
        cand_required = set(cand.get("required") or [])
        for name in sorted(set(base_props) | set(cand_props)):
            sub_path = f"{field_path}.{name}" if field_path else name
            sub_target = _join_target(prefix, sub_path)
            if name not in cand_props:
                kind = "request_field_removed" if direction == "request" else "response_field_removed"
                self._emit(kind, path, method, location, sub_target, f"field {name!r} removed")
                continue
            if name not in base_props:
                if direction == "request":
                    kind = "request_field_added_required" if name in cand_required else "request_field_added_optional"
                else:
                    kind = "response_field_added"
                self._emit(kind, path, method, location, sub_target, f"field {name!r} added")
                continue
            self._diff_required_flag(
                name in base_required, name in cand_required, direction, path, method, location, sub_target, name
            )
            self._diff_schema(
                base_props[name], cand_props[name], direction, path, method, location, prefix, sub_path
            )

        if "items" in base or "items" in cand:
            self._diff_schema(
                base.get("items"), cand.get("items"), direction, path, method, location, prefix, f"{field_path}[]"
            )

    def _diff_required_flag(
        self,
        was_required: bool,
        is_required: bool,
        direction: str,
        path: str,
        method: str | None,
        location: str | None,
        target: str | None,
        name: str,
    ) -> None:
        if was_required == is_required:
            return
        if direction == "request":
            kind = "request_field_became_required" if is_required else "request_field_became_optional"
        else:
            kind = "response_field_became_required" if is_required else "response_field_became_optional"
        state = "required" if is_required else "optional"
        self._emit(kind, path, method, location, target, f"field {name!r} became {state}")

    def _diff_enum(
        self,
        base: Mapping[str, Any],
        cand: Mapping[str, Any],
        path: str,
        method: str | None,
        location: str | None,
        target: str | None,
    ) -> None:
        base_enum = base.get("enum")
        cand_enum = cand.get("enum")
        if base_enum is None and cand_enum is None:
            return
        if base_enum is None:
            self._emit("enum_added", path, method, location, target, f"enum added: {json.dumps(cand_enum)}")
            return
        if cand_enum is None:
            self._emit("enum_removed", path, method, location, target, "enum removed")
            return
        base_keys = _enum_keys(list(base_enum))
        cand_keys = _enum_keys(list(cand_enum))
        removed = [base_keys[k] for k in sorted(base_keys) if k not in cand_keys]
        added = [cand_keys[k] for k in sorted(cand_keys) if k not in base_keys]
        if removed:
            self._emit("enum_narrowed", path, method, location, target, f"enum values removed: {json.dumps(removed)}")
        if added:
            self._emit("enum_widened", path, method, location, target, f"enum values added: {json.dumps(added)}")
