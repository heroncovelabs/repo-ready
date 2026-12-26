"""Compare two OpenAPI 3.x documents (subset) and classify each change.

Pure standard library.  :func:`diff_openapi` compares the ``paths`` of a base
and a candidate document and returns an :class:`OpenApiDiff` holding one
:class:`ChangeRecord` per difference, sorted deterministically, plus the
gate verdict ``has_breaking_changes``.

Covered parts of the document
-----------------------------
- paths and HTTP methods (path-level ``parameters`` apply to every method);
- parameters, identified by ``(in, name)``; a parameter is required when its
  ``required`` is ``true`` or its location is ``path``;
- ``requestBody`` (required flag and media types) and its schema;
- ``responses`` keyed by status code, with media types and schemas;
- schemas: ``properties`` (recursively), ``items``, ``type`` and ``enum``.

Local ``$ref`` pointers (``#/...``) are resolved in both documents.  Recursive
schemas are compared once per pair of nodes, so they do not loop.

Classification
--------------
Breaking (``severity == "breaking"``):
    ``path_removed``, ``operation_removed``, ``parameter_added_required``,
    ``parameter_became_required``, ``request_body_added_required``,
    ``request_body_became_required``, ``request_media_type_removed``,
    ``request_field_added_required``, ``request_field_became_required``,
    ``response_status_removed``, ``response_media_type_removed``,
    ``response_property_removed``, ``enum_narrowed`` (values removed, or an
    enum introduced where there was none) and ``type_changed``.
Non-breaking (``severity == "non_breaking"``):
    ``path_added``, ``operation_added``, ``parameter_removed``,
    ``parameter_added_optional``, ``parameter_became_optional``,
    ``request_body_removed``, ``request_body_added_optional``,
    ``request_body_became_optional``, ``request_media_type_added``,
    ``request_field_removed``, ``request_field_added_optional``,
    ``request_field_became_optional``, ``response_status_added``,
    ``response_media_type_added``, ``response_property_added`` and
    ``enum_widened`` (values added, or the enum removed altogether).

Enums are narrowing breaking changes in responses as well as in requests.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "KIND_SEVERITY",
    "NON_BREAKING",
    "ChangeRecord",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Operation keys of a path item, in OpenAPI order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Severity of every change kind this module can report.
KIND_SEVERITY = {
    "path_removed": BREAKING,
    "path_added": NON_BREAKING,
    "operation_removed": BREAKING,
    "operation_added": NON_BREAKING,
    "parameter_removed": NON_BREAKING,
    "parameter_added_required": BREAKING,
    "parameter_added_optional": NON_BREAKING,
    "parameter_became_required": BREAKING,
    "parameter_became_optional": NON_BREAKING,
    "request_body_removed": NON_BREAKING,
    "request_body_added_required": BREAKING,
    "request_body_added_optional": NON_BREAKING,
    "request_body_became_required": BREAKING,
    "request_body_became_optional": NON_BREAKING,
    "request_media_type_removed": BREAKING,
    "request_media_type_added": NON_BREAKING,
    "request_field_removed": NON_BREAKING,
    "request_field_added_required": BREAKING,
    "request_field_added_optional": NON_BREAKING,
    "request_field_became_required": BREAKING,
    "request_field_became_optional": NON_BREAKING,
    "response_status_removed": BREAKING,
    "response_status_added": NON_BREAKING,
    "response_media_type_removed": BREAKING,
    "response_media_type_added": NON_BREAKING,
    "response_property_removed": BREAKING,
    "response_property_added": NON_BREAKING,
    "enum_narrowed": BREAKING,
    "enum_widened": NON_BREAKING,
    "type_changed": BREAKING,
}


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``method`` is ``None`` for path-level changes.  ``location`` is ``"path"``,
    ``"operation"``, the parameter's ``in`` value, ``"request_body"`` or
    ``"response"``.  ``name`` is the parameter name, the status code, the media
    type, or the dotted schema field path (``address.zip``, ``tags[]``)
    prefixed by the media type, or ``None`` when not applicable.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    location: str | None
    name: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "severity": self.severity,
            "kind": self.kind,
            "path": self.path,
            "method": self.method,
            "location": self.location,
            "name": self.name,
            "message": self.message,
        }


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted change records and the gate verdict."""

    changes: tuple[ChangeRecord, ...] = field(default_factory=tuple)
    has_breaking_changes: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and classify every difference."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents (mappings)")
    differ = _Differ(base, candidate)
    differ.run()
    changes = tuple(sorted(differ.changes, key=_sort_key))
    return OpenApiDiff(
        changes=changes,
        has_breaking_changes=any(change.severity == BREAKING for change in changes),
    )


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        change.method or "",
        change.location or "",
        change.name or "",
        change.kind,
        change.severity,
        change.message,
    )


def _deref(document: Mapping, node: object) -> object:
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"unsupported $ref {ref!r}; only local '#/' pointers are resolved")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        target: object = document
        for part in ref[2:].split("/"):
            key = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or key not in target:
                raise ValueError(f"$ref {ref!r} does not resolve")
            target = target[key]
        node = target
    return node


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _text(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _enum_map(schema: Mapping) -> dict[str, object] | None:
    values = schema.get("enum")
    if not isinstance(values, list):
        return None
    return {_text(value): value for value in values}


def _required_names(schema: Mapping) -> set[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {name for name in required if isinstance(name, str)}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.cand = candidate
        self.changes: list[ChangeRecord] = []
        self.path = ""
        self.method: str | None = None

    # -- helpers -----------------------------------------------------------

    def emit(self, kind: str, location: str | None, name: str | None, detail: str = "") -> None:
        parts = [part for part in (
            self.method.upper() if self.method else None,
            self.path,
            location,
            name,
        ) if part]
        message = f"{kind}: {' '.join(parts)}"
        if detail:
            message += f" ({detail})"
        self.changes.append(ChangeRecord(
            severity=KIND_SEVERITY[kind],
            kind=kind,
            path=self.path,
            method=self.method,
            location=location,
            name=name,
            message=message,
        ))

    def deref_base(self, node: object) -> object:
        return _deref(self.base, node)

    def deref_cand(self, node: object) -> object:
        return _deref(self.cand, node)

    # -- document level ----------------------------------------------------

    def run(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        cand_paths = _mapping(self.cand.get("paths"))
        for path in sorted(set(base_paths) | set(cand_paths)):
            self.path = path
            self.method = None
            if path not in cand_paths:
                self.emit("path_removed", "path", None)
                continue
            if path not in base_paths:
                self.emit("path_added", "path", None)
                continue
            base_item = _mapping(self.deref_base(base_paths[path]))
            cand_item = _mapping(self.deref_cand(cand_paths[path]))
            for method in HTTP_METHODS:
                self.method = method
                base_op = _mapping(base_item.get(method))
                cand_op = _mapping(cand_item.get(method))
                if method not in base_item and method not in cand_item:
                    continue
                if method not in cand_item:
                    self.emit("operation_removed", "operation", None)
                elif method not in base_item:
                    self.emit("operation_added", "operation", None)
                else:
                    self.compare_operation(base_item, base_op, cand_item, cand_op)
            self.method = None

    def compare_operation(
        self,
        base_item: Mapping,
        base_op: Mapping,
        cand_item: Mapping,
        cand_op: Mapping,
    ) -> None:
        self.compare_parameters(base_item, base_op, cand_item, cand_op)
        self.compare_request_body(base_op, cand_op)
        self.compare_responses(base_op, cand_op)

    # -- parameters --------------------------------------------------------

    def _parameters(self, side: str, item: Mapping, op: Mapping) -> dict[tuple[str, str], Mapping]:
        deref = self.deref_base if side == "base" else self.deref_cand
        merged: dict[tuple[str, str], Mapping] = {}
        for source in (item.get("parameters"), op.get("parameters")):
            if not isinstance(source, list):
                continue
            for raw in source:
                param = _mapping(deref(raw))
                location, name = param.get("in"), param.get("name")
                if isinstance(location, str) and isinstance(name, str):
                    merged[(location, name)] = param
        return merged

    @staticmethod
    def _param_required(param: Mapping) -> bool:
        return param.get("in") == "path" or param.get("required") is True

    def compare_parameters(
        self,
        base_item: Mapping,
        base_op: Mapping,
        cand_item: Mapping,
        cand_op: Mapping,
    ) -> None:
        base_params = self._parameters("base", base_item, base_op)
        cand_params = self._parameters("cand", cand_item, cand_op)
        for key in sorted(set(base_params) | set(cand_params)):
            location, name = key
            if key not in cand_params:
                self.emit("parameter_removed", location, name)
                continue
            cand_param = cand_params[key]
            if key not in base_params:
                if self._param_required(cand_param):
                    self.emit("parameter_added_required", location, name)
                else:
                    self.emit("parameter_added_optional", location, name)
                continue
            base_param = base_params[key]
            was, now = self._param_required(base_param), self._param_required(cand_param)
            if now and not was:
                self.emit("parameter_became_required", location, name)
            elif was and not now:
                self.emit("parameter_became_optional", location, name)
            if "schema" in base_param and "schema" in cand_param:
                self.compare_schema(
                    "request", base_param["schema"], cand_param["schema"],
                    location, name, "",
                )

    # -- request body ------------------------------------------------------

    def compare_request_body(self, base_op: Mapping, cand_op: Mapping) -> None:
        base_rb = _mapping(self.deref_base(base_op.get("requestBody")))
        cand_rb = _mapping(self.deref_cand(cand_op.get("requestBody")))
        has_base = "requestBody" in base_op
        has_cand = "requestBody" in cand_op
        if not has_base and not has_cand:
            return
        if not has_base:
            kind = "request_body_added_required" if cand_rb.get("required") is True else "request_body_added_optional"
            self.emit(kind, "request_body", None)
            return
        if not has_cand:
            self.emit("request_body_removed", "request_body", None)
            return
        was, now = base_rb.get("required") is True, cand_rb.get("required") is True
        if now and not was:
            self.emit("request_body_became_required", "request_body", None)
        elif was and not now:
            self.emit("request_body_became_optional", "request_body", None)
        self.compare_media_types(
            "request", base_rb, cand_rb, "request_body",
            removed="request_media_type_removed", added="request_media_type_added",
        )

    # -- responses ---------------------------------------------------------

    def compare_responses(self, base_op: Mapping, cand_op: Mapping) -> None:
        base_resp = _mapping(self.deref_base(base_op.get("responses")))
        cand_resp = _mapping(self.deref_cand(cand_op.get("responses")))
        base_codes = {str(code): value for code, value in base_resp.items()}
        cand_codes = {str(code): value for code, value in cand_resp.items()}
        for code in sorted(set(base_codes) | set(cand_codes)):
            if code not in cand_codes:
                self.emit("response_status_removed", "response", code)
                continue
            if code not in base_codes:
                self.emit("response_status_added", "response", code)
                continue
            self.compare_media_types(
                "response",
                _mapping(self.deref_base(base_codes[code])),
                _mapping(self.deref_cand(cand_codes[code])),
                "response",
                removed="response_media_type_removed",
                added="response_media_type_added",
                name_prefix=code,
            )

    # -- content and schemas -----------------------------------------------

    def compare_media_types(
        self,
        direction: str,
        base_node: Mapping,
        cand_node: Mapping,
        location: str,
        *,
        removed: str,
        added: str,
        name_prefix: str = "",
    ) -> None:
        base_content = _mapping(self.deref_base(base_node.get("content")))
        cand_content = _mapping(self.deref_cand(cand_node.get("content")))
        for media in sorted(set(base_content) | set(cand_content)):
            label = f"{name_prefix}:{media}" if name_prefix else media
            if media not in cand_content:
                self.emit(removed, location, label)
                continue
            if media not in base_content:
                self.emit(added, location, label)
                continue
            base_media = _mapping(self.deref_base(base_content[media]))
            cand_media = _mapping(self.deref_cand(cand_content[media]))
            if "schema" in base_media and "schema" in cand_media:
                self.compare_schema(direction, base_media["schema"], cand_media["schema"], location, label, "")

    def compare_schema(
        self,
        direction: str,
        base_raw: object,
        cand_raw: object,
        location: str,
        name: str,
        field_path: str,
        _stack: frozenset | None = None,
    ) -> None:
        """Compare two schemas; ``direction`` is ``"request"`` or ``"response"``."""
        base_schema = self.deref_base(base_raw)
        cand_schema = self.deref_cand(cand_raw)
        if not isinstance(base_schema, Mapping) or not isinstance(cand_schema, Mapping):
            return
        pair = (id(base_schema), id(cand_schema))
        stack = _stack or frozenset()
        if pair in stack:
            return
        stack = stack | {pair}

        label = f"{name}:{field_path}" if field_path else name
        self._compare_scalar(base_schema, cand_schema, location, label)

        base_props = _mapping(base_schema.get("properties"))
        cand_props = _mapping(cand_schema.get("properties"))
        base_req = _required_names(base_schema)
        cand_req = _required_names(cand_schema)
        for prop in sorted(set(base_props) | set(cand_props)):
            child = f"{field_path}.{prop}" if field_path else prop
            child_label = f"{name}:{child}"
            if prop not in cand_props:
                if direction == "request":
                    self.emit("request_field_removed", location, child_label)
                else:
                    self.emit("response_property_removed", location, child_label)
                continue
            if prop not in base_props:
                if direction == "request":
                    if prop in cand_req:
                        self.emit("request_field_added_required", location, child_label)
                    else:
                        self.emit("request_field_added_optional", location, child_label)
                else:
                    self.emit("response_property_added", location, child_label)
                continue
            if direction == "request":
                if prop in cand_req and prop not in base_req:
                    self.emit("request_field_became_required", location, child_label)
                elif prop in base_req and prop not in cand_req:
                    self.emit("request_field_became_optional", location, child_label)
            self.compare_schema(
                direction, base_props[prop], cand_props[prop], location, name, child, stack,
            )

        if "items" in base_schema and "items" in cand_schema:
            self.compare_schema(
                direction, base_schema["items"], cand_schema["items"],
                location, name, f"{field_path}[]", stack,
            )

    def _compare_scalar(self, base: Mapping, cand: Mapping, location: str, label: str) -> None:
        if "type" in base and "type" in cand and _text(base["type"]) != _text(cand["type"]):
            self.emit("type_changed", location, label, f"{_text(base['type'])} -> {_text(cand['type'])}")
        base_enum, cand_enum = _enum_map(base), _enum_map(cand)
        if base_enum is None and cand_enum is None:
            return
        if base_enum is None:
            self.emit("enum_narrowed", location, label, "enum introduced")
            return
        if cand_enum is None:
            self.emit("enum_widened", location, label, "enum removed")
            return
        removed = sorted(set(base_enum) - set(cand_enum))
        added = sorted(set(cand_enum) - set(base_enum))
        if removed:
            self.emit("enum_narrowed", location, label, f"values removed: {', '.join(removed)}")
        if added:
            self.emit("enum_widened", location, label, f"values added: {', '.join(added)}")
