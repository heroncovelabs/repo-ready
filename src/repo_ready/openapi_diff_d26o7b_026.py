"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes a *base* and a
*candidate* document (mappings, as returned by :func:`json.loads`) and walks
the subset of the specification that clients depend on:

- ``paths`` and the HTTP methods under each path;
- ``parameters``: path-level parameters are merged with each operation's own,
  identified by ``(in, name)``;
- ``requestBody``: its ``required`` flag and the schema of each media type;
- ``responses``: the status codes and the schema of each media type;
- schemas: ``type``, ``enum``, ``properties`` (recursively), ``required`` and
  ``items``.

Local ``$ref`` pointers (``#/components/...``) are resolved on both sides;
recursive schemas are compared once per pair of references.  ``allOf``,
``oneOf``, ``anyOf``, ``additionalProperties`` and headers are not compared.

Each difference is a :class:`ChangeRecord`.  Whether it is breaking depends on
which side of the exchange it is on, because a client that sends less is not
broken by a server that reads less, and a client that reads less is:

``request`` side (parameters, request bodies, request schemas)
    breaking: a path or method removed, a parameter or request body that
    became required, a new required parameter, request body or request
    field, a media type removed, a type changed, an enum added to a field
    that had none, an enum value removed (narrowed).
    non-breaking: removed parameters, request bodies or request fields,
    relaxed (required to optional) requirements, added optional fields,
    widened enums.
``response`` side (responses and response schemas)
    breaking: a path or method removed, a status code or media type removed,
    a response property removed, a response property that became optional,
    a type changed, an enum added to a field that had none, an enum value
    removed (narrowed).
    non-breaking: added paths, methods, status codes, media types and
    properties; a response property that became required; widened enums.

Enums are narrowed the same way on requests and responses.  Changes are
returned sorted by path, method, location, kind and message, so the result
depends only on the documents' contents, not on key order.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ChangeRecord",
    "DiffReport",
    "compare_openapi",
]

#: HTTP methods that a path item may declare operations under.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Every kind of change a :class:`ChangeRecord` can carry.
CHANGE_KINDS = (
    "path_removed",
    "path_added",
    "method_removed",
    "method_added",
    "parameter_removed",
    "parameter_added",
    "parameter_became_required",
    "parameter_became_optional",
    "request_body_added",
    "request_body_removed",
    "request_body_became_required",
    "request_body_became_optional",
    "status_code_removed",
    "status_code_added",
    "media_type_removed",
    "media_type_added",
    "property_removed",
    "property_added",
    "property_became_required",
    "property_became_optional",
    "type_changed",
    "enum_added",
    "enum_removed",
    "enum_value_removed",
    "enum_value_added",
)

#: Kinds that are breaking on the request side (and on the response side,
#: where the rule is the same).  Side-dependent kinds are decided in code.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "method_removed",
        "parameter_became_required",
        "request_body_became_required",
        "status_code_removed",
        "media_type_removed",
        "type_changed",
        "enum_added",
        "enum_value_removed",
    }
)

_MAX_REF_HOPS = 32


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``path`` is the URL path.  ``method`` is the lower-case HTTP method, or
    ``None`` for path-level changes.  ``location`` names the element inside
    the operation, for example ``parameter:query:limit``,
    ``requestBody[application/json].address.zip`` or
    ``response[404][application/json].id``; it is ``None`` for path and
    method changes.  ``breaking`` is the verdict for this change.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "breaking": self.breaking,
            "path": self.path,
            "method": self.method,
            "location": self.location,
            "message": self.message,
        }


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """True when at least one change is breaking; the CI gate verdict."""
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if not change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def compare_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare ``base`` with ``candidate`` and classify every difference.

    Raises :class:`TypeError` when a document or its ``paths`` is not a
    mapping, and :class:`ValueError` for a ``$ref`` that cannot be resolved
    inside its own document.
    """
    return _Differ(_document(base, "base"), _document(candidate, "candidate")).run()


def _document(document: object, label: str) -> Mapping:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} document must be a mapping, not {type(document).__name__}")
    return document


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _strings(value: object) -> set[str]:
    if not isinstance(value, (list, tuple)):
        return set()
    return {item for item in value if isinstance(item, str)}


def _enum_key(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _sorted_values(values: list) -> str:
    return ", ".join(sorted(json.dumps(value, sort_keys=True, default=str) for value in values))


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self._docs = {"base": base, "candidate": candidate}
        self._changes: list[ChangeRecord] = []

    def run(self) -> DiffReport:
        base_paths = _mapping(self._docs["base"].get("paths"))
        cand_paths = _mapping(self._docs["candidate"].get("paths"))
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self._add("path_removed", path, None, None, f"path {path} was removed")
            elif path not in base_paths:
                self._add("path_added", path, None, None, f"path {path} was added")
            else:
                self._compare_path_item(path, base_paths[path], cand_paths[path])
        changes = tuple(sorted(self._changes, key=_sort_key))
        return DiffReport(changes=changes)

    def _add(
        self,
        kind: str,
        path: str,
        method: str | None,
        location: str | None,
        message: str,
        breaking: bool | None = None,
    ) -> None:
        if breaking is None:
            breaking = kind in BREAKING_KINDS
        self._changes.append(ChangeRecord(kind, breaking, path, method, location, message))

    def _resolve(self, side: str, node: object) -> object:
        """Follow local ``$ref`` pointers in ``side``'s document."""
        hops = 0
        while isinstance(node, Mapping) and "$ref" in node:
            hops += 1
            if hops > _MAX_REF_HOPS:
                raise ValueError(f"$ref chain too long in {side} document")
            node = self._lookup(side, node["$ref"])
        return node

    def _lookup(self, side: str, ref: object) -> object:
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"unsupported $ref {ref!r} in {side} document; only local refs")
        node: object = self._docs[side]
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"$ref {ref!r} does not resolve in {side} document")
            node = node[token]
        return node

    def _compare_path_item(self, path: str, base_item: object, cand_item: object) -> None:
        base_item = _mapping(self._resolve("base", base_item))
        cand_item = _mapping(self._resolve("candidate", cand_item))
        for method in HTTP_METHODS:
            in_base = method in base_item
            in_cand = method in cand_item
            if in_base and not in_cand:
                self._add("method_removed", path, method, None, f"{method.upper()} {path} was removed")
            elif in_cand and not in_base:
                self._add("method_added", path, method, None, f"{method.upper()} {path} was added")
            elif in_base and in_cand:
                self._compare_operation(path, method, base_item, cand_item)

    def _compare_operation(self, path: str, method: str, base_path: Mapping, cand_path: Mapping) -> None:
        base_op = _mapping(self._resolve("base", base_path[method]))
        cand_op = _mapping(self._resolve("candidate", cand_path[method]))
        self._compare_parameters(path, method, base_path, base_op, cand_path, cand_op)
        self._compare_request_body(path, method, base_op.get("requestBody"), cand_op.get("requestBody"))
        self._compare_responses(path, method, base_op.get("responses"), cand_op.get("responses"))

    def _effective_parameters(self, side: str, path_item: Mapping, operation: Mapping) -> dict:
        """Path-level parameters overridden by the operation's, keyed by (in, name)."""
        params: dict[tuple[str, str], Mapping] = {}
        for source in (path_item.get("parameters"), operation.get("parameters")):
            if not isinstance(source, (list, tuple)):
                continue
            for raw in source:
                param = _mapping(self._resolve(side, raw))
                location, name = param.get("in"), param.get("name")
                if isinstance(location, str) and isinstance(name, str):
                    params[(location, name)] = param
        return params

    def _compare_parameters(
        self, path: str, method: str, base_path: Mapping, base_op: Mapping, cand_path: Mapping, cand_op: Mapping
    ) -> None:
        base_params = self._effective_parameters("base", base_path, base_op)
        cand_params = self._effective_parameters("candidate", cand_path, cand_op)
        for key in sorted(set(base_params) | set(cand_params)):
            location_in, name = key
            loc = f"parameter:{location_in}:{name}"
            if key not in cand_params:
                self._add("parameter_removed", path, method, loc, f"parameter {name} ({location_in}) was removed")
                continue
            cand_param = cand_params[key]
            if key not in base_params:
                required = _is_required(location_in, cand_param)
                self._add(
                    "parameter_added",
                    path,
                    method,
                    loc,
                    f"parameter {name} ({location_in}) was added",
                    breaking=required,
                )
                continue
            base_param = base_params[key]
            base_req = _is_required(location_in, base_param)
            cand_req = _is_required(location_in, cand_param)
            if cand_req and not base_req:
                self._add("parameter_became_required", path, method, loc, f"parameter {name} ({location_in}) became required")
            elif base_req and not cand_req:
                self._add("parameter_became_optional", path, method, loc, f"parameter {name} ({location_in}) became optional")
            if base_param.get("schema") is not None or cand_param.get("schema") is not None:
                self._compare_schema(
                    "request", base_param.get("schema"), cand_param.get("schema"), loc, path, method, frozenset()
                )

    def _compare_request_body(self, path: str, method: str, base_raw: object, cand_raw: object) -> None:
        base_rb = self._resolve("base", base_raw) if base_raw is not None else None
        cand_rb = self._resolve("candidate", cand_raw) if cand_raw is not None else None
        if base_rb is None and cand_rb is None:
            return
        if base_rb is None:
            required = bool(_mapping(cand_rb).get("required"))
            self._add("request_body_added", path, method, "requestBody", "request body was added", breaking=required)
            base_content: Mapping = {}
        elif cand_rb is None:
            self._add("request_body_removed", path, method, "requestBody", "request body was removed", breaking=False)
            return
        else:
            base_req = bool(_mapping(base_rb).get("required"))
            cand_req = bool(_mapping(cand_rb).get("required"))
            if cand_req and not base_req:
                self._add("request_body_became_required", path, method, "requestBody", "request body became required")
            elif base_req and not cand_req:
                self._add("request_body_became_optional", path, method, "requestBody", "request body became optional")
            base_content = _mapping(_mapping(base_rb).get("content"))
        cand_content = _mapping(_mapping(cand_rb).get("content"))
        self._compare_content("request", path, method, "requestBody", base_content, cand_content)

    def _compare_responses(self, path: str, method: str, base_raw: object, cand_raw: object) -> None:
        base_resp = _mapping(base_raw)
        cand_resp = _mapping(cand_raw)
        for status in sorted(set(base_resp) | set(cand_resp), key=str):
            status_key = str(status)
            loc = f"response[{status_key}]"
            if status not in cand_resp:
                self._add("status_code_removed", path, method, loc, f"response {status_key} was removed")
                continue
            if status not in base_resp:
                self._add("status_code_added", path, method, loc, f"response {status_key} was added")
                continue
            base_content = _mapping(_mapping(self._resolve("base", base_resp[status])).get("content"))
            cand_content = _mapping(_mapping(self._resolve("candidate", cand_resp[status])).get("content"))
            self._compare_content("response", path, method, loc, base_content, cand_content)

    def _compare_content(
        self, side: str, path: str, method: str, prefix: str, base_content: Mapping, cand_content: Mapping
    ) -> None:
        for media in sorted(set(base_content) | set(cand_content), key=str):
            loc = f"{prefix}[{media}]"
            if media not in cand_content:
                self._add("media_type_removed", path, method, loc, f"media type {media} was removed")
            elif media not in base_content:
                self._add("media_type_added", path, method, loc, f"media type {media} was added")
            else:
                base_schema = _mapping(base_content[media]).get("schema")
                cand_schema = _mapping(cand_content[media]).get("schema")
                if base_schema is not None and cand_schema is not None:
                    self._compare_schema(side, base_schema, cand_schema, loc, path, method, frozenset())

    def _compare_schema(
        self,
        side: str,
        base_raw: object,
        cand_raw: object,
        loc: str,
        path: str,
        method: str,
        stack: frozenset,
    ) -> None:
        """Compare two schemas; ``side`` is ``request`` or ``response``.

        ``stack`` holds the pairs of references being compared, so a recursive
        schema is compared once rather than forever.
        """
        ref_pair = (
            base_raw.get("$ref") if isinstance(base_raw, Mapping) else None,
            cand_raw.get("$ref") if isinstance(cand_raw, Mapping) else None,
        )
        if ref_pair != (None, None):
            if ref_pair in stack:
                return
            stack = stack | {ref_pair}
        base = _mapping(self._resolve("base", base_raw))
        cand = _mapping(self._resolve("candidate", cand_raw))

        self._compare_type(base, cand, loc, path, method)
        self._compare_enum(base, cand, loc, path, method)

        base_props = _mapping(base.get("properties"))
        cand_props = _mapping(cand.get("properties"))
        base_required = _strings(base.get("required"))
        cand_required = _strings(cand.get("required"))
        for name in sorted(set(base_props) | set(cand_props)):
            field = f"{loc}.{name}"
            if name not in cand_props:
                breaking = side == "response"
                self._add(
                    "property_removed",
                    path,
                    method,
                    field,
                    f"property {name} was removed",
                    breaking=breaking,
                )
                continue
            if name not in base_props:
                breaking = side == "request" and name in cand_required
                self._add(
                    "property_added",
                    path,
                    method,
                    field,
                    f"property {name} was added" + (" as required" if name in cand_required else ""),
                    breaking=breaking,
                )
                continue
            if name in cand_required and name not in base_required:
                breaking = side == "request"
                self._add(
                    "property_became_required",
                    path,
                    method,
                    field,
                    f"property {name} became required",
                    breaking=breaking,
                )
            elif name in base_required and name not in cand_required:
                breaking = side == "response"
                self._add(
                    "property_became_optional",
                    path,
                    method,
                    field,
                    f"property {name} became optional",
                    breaking=breaking,
                )
            self._compare_schema(side, base_props[name], cand_props[name], field, path, method, stack)

        if "items" in base or "items" in cand:
            self._compare_schema(
                side, base.get("items"), cand.get("items"), f"{loc}.items", path, method, stack
            )

    def _compare_type(self, base: Mapping, cand: Mapping, loc: str, path: str, method: str) -> None:
        if "type" not in base or "type" not in cand:
            return
        base_type = _type_set(base["type"])
        cand_type = _type_set(cand["type"])
        if base_type != cand_type:
            self._add(
                "type_changed",
                path,
                method,
                loc,
                f"type changed from {', '.join(sorted(base_type))} to {', '.join(sorted(cand_type))}",
            )

    def _compare_enum(self, base: Mapping, cand: Mapping, loc: str, path: str, method: str) -> None:
        base_enum = base.get("enum")
        cand_enum = cand.get("enum")
        if not isinstance(base_enum, list) and not isinstance(cand_enum, list):
            return
        if isinstance(cand_enum, list) and not isinstance(base_enum, list):
            self._add("enum_added", path, method, loc, "enum was added (values narrowed from any)")
            return
        if isinstance(base_enum, list) and not isinstance(cand_enum, list):
            self._add("enum_removed", path, method, loc, "enum was removed (values widened to any)")
            return
        base_keys = {_enum_key(value): value for value in base_enum}
        cand_keys = {_enum_key(value): value for value in cand_enum}
        removed = [base_keys[key] for key in base_keys if key not in cand_keys]
        added = [cand_keys[key] for key in cand_keys if key not in base_keys]
        if removed:
            self._add("enum_value_removed", path, method, loc, f"enum values removed: {_sorted_values(removed)}")
        if added:
            self._add("enum_value_added", path, method, loc, f"enum values added: {_sorted_values(added)}")


def _type_set(value: object) -> set[str]:
    if isinstance(value, (list, tuple)):
        return {str(item) for item in value}
    return {str(value)}


def _is_required(location_in: str, param: Mapping) -> bool:
    return location_in == "path" or param.get("required") is True


def _sort_key(change: ChangeRecord) -> tuple:
    return (change.path, change.method or "", change.location or "", change.kind, change.message)
