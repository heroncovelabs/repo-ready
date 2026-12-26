"""Compare two OpenAPI 3.x documents and classify breaking API changes.

Pure standard library.  :func:`compare_openapi_specs` walks the ``paths`` of a
base and a candidate document and returns an :class:`OpenApiDiffReport` that
holds one :class:`ChangeRecord` per difference, sorted deterministically, and a
``has_breaking_changes`` gate verdict.

Compared, in this subset:

- paths and their HTTP methods (operations);
- parameters, identified by ``(in, name)``; path-level parameters are merged
  with operation-level ones, and a path parameter is always required;
- the request body: its required flag and its media types;
- response status codes and their media types;
- schemas of parameters, request bodies and responses: ``type``, ``enum``,
  ``properties`` and ``items``, recursively.  Local ``$ref`` pointers such as
  ``#/components/schemas/Pet`` are resolved; a reference cycle is compared once.

Classification.  A change is breaking when a client written against the base
document can fail against the candidate:

==========================================  ==========
Change                                      Class
==========================================  ==========
path, operation, status code, media type,   removed:
request body, response property             breaking
--------------------------------------------  ----------
path, operation, status code, media type,   added:
optional parameter, optional request field, non-breaking
response property, request body (optional)
--------------------------------------------  ----------
required parameter or request field added   breaking
optional parameter or request field made    breaking
required; request body made required
optional parameter, request field or body   non-breaking
made optional (or no longer required)
request field removed                       non-breaking
``type`` changed (both sides declare it)    breaking
enum narrowed: a value removed, or an enum  breaking
added where none was declared (responses
and requests alike)
enum widened: a value added, or an enum     non-breaking
removed altogether
==========================================  ==========

Response fields are not checked for ``required``.  Schema composition keywords
(``allOf``, ``oneOf``, ``anyOf``) are not expanded.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "ChangeRecord",
    "HTTP_METHODS",
    "OpenApiDiffReport",
    "compare_openapi_specs",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``target`` addresses the changed element inside the operation, for example
    ``parameters.query.limit``, ``requestBody.application/json.address.zip`` or
    ``responses.200.application/json.id``; it is empty for path-level changes.
    """

    kind: str
    path: str
    method: str | None
    target: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records and the gate verdict ``has_breaking_changes``."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


class _Collector:
    def __init__(self) -> None:
        self.records: list[ChangeRecord] = []

    def add(
        self,
        kind: str,
        path: str,
        method: str | None,
        target: str,
        breaking: bool,
        message: str,
    ) -> None:
        self.records.append(ChangeRecord(kind, path, method, target, breaking, message))


def compare_openapi_specs(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare two OpenAPI 3.x documents given as mappings.

    Raises :class:`TypeError` when a document is not a mapping and
    :class:`ValueError` when a local ``$ref`` cannot be resolved.
    """
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents (mappings)")
    collector = _Collector()
    _Comparison(base, candidate, collector).run()
    records = sorted(
        collector.records,
        key=lambda r: (r.path, r.method or "", r.target, r.kind, r.message),
    )
    return OpenApiDiffReport(
        changes=tuple(records),
        has_breaking_changes=any(r.breaking for r in records),
    )


class _Comparison:
    def __init__(self, base: Mapping, candidate: Mapping, collector: _Collector) -> None:
        self.docs = {"base": base, "candidate": candidate}
        self.out = collector

    # -- top level -----------------------------------------------------------

    def run(self) -> None:
        base_paths = self._paths("base")
        cand_paths = self._paths("candidate")
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self.out.add(
                    "path_removed", path, None, "", True,
                    f"path {path} was removed",
                )
            elif path not in base_paths:
                self.out.add(
                    "path_added", path, None, "", False,
                    f"path {path} was added",
                )
            else:
                self._compare_path(path, base_paths[path], cand_paths[path])

    def _paths(self, side: str) -> dict[str, Mapping]:
        doc = self.docs[side]
        paths = doc.get("paths") or {}
        if not isinstance(paths, Mapping):
            raise ValueError(f"{side} document has a non-mapping 'paths'")
        return {str(key): _resolve_in(doc, value) or {} for key, value in paths.items()}

    def _operations(self, side: str, item: Mapping) -> dict[str, Mapping]:
        doc = self.docs[side]
        return {
            method: _resolve_in(doc, item[method])
            for method in HTTP_METHODS
            if method in item
        }

    def _compare_path(self, path: str, base_item: Mapping, cand_item: Mapping) -> None:
        base_ops = self._operations("base", base_item)
        cand_ops = self._operations("candidate", cand_item)
        for method in sorted(set(base_ops) | set(cand_ops)):
            if method not in cand_ops:
                self.out.add(
                    "operation_removed", path, method, "", True,
                    f"{method.upper()} {path} was removed",
                )
            elif method not in base_ops:
                self.out.add(
                    "operation_added", path, method, "", False,
                    f"{method.upper()} {path} was added",
                )
            else:
                self._compare_operation(
                    path,
                    method,
                    base_item,
                    base_ops[method],
                    cand_item,
                    cand_ops[method],
                )

    def _compare_operation(
        self,
        path: str,
        method: str,
        base_item: Mapping,
        base_op: Mapping,
        cand_item: Mapping,
        cand_op: Mapping,
    ) -> None:
        self._compare_parameters(
            path, method,
            self._effective_parameters("base", base_item, base_op),
            self._effective_parameters("candidate", cand_item, cand_op),
        )
        self._compare_request_body(path, method, base_op, cand_op)
        self._compare_responses(path, method, base_op, cand_op)

    # -- parameters ----------------------------------------------------------

    def _effective_parameters(self, side: str, item: Mapping, op: Mapping) -> dict:
        doc = self.docs[side]
        merged: dict[tuple[str, str], Mapping] = {}
        for source in (item.get("parameters") or [], op.get("parameters") or []):
            for raw in source:
                param = _resolve_in(doc, raw)
                if not isinstance(param, Mapping) or "name" not in param or "in" not in param:
                    raise ValueError(f"{side} document has a malformed parameter")
                merged[(str(param["in"]), str(param["name"]))] = param
        return merged

    def _compare_parameters(
        self, path: str, method: str, base: dict, cand: dict
    ) -> None:
        for key in sorted(set(base) | set(cand)):
            location, name = key
            target = f"parameters.{location}.{name}"
            if key not in cand:
                self.out.add(
                    "parameter_removed", path, method, target, False,
                    f"{location} parameter {name} was removed",
                )
                continue
            if key not in base:
                required = _param_required(location, cand[key])
                self.out.add(
                    "parameter_added_required" if required else "parameter_added_optional",
                    path, method, target, required,
                    f"{location} parameter {name} was added"
                    + (" as required" if required else " as optional"),
                )
                continue
            req_base = _param_required(location, base[key])
            req_cand = _param_required(location, cand[key])
            if req_cand and not req_base:
                self.out.add(
                    "parameter_made_required", path, method, target, True,
                    f"{location} parameter {name} became required",
                )
            elif req_base and not req_cand:
                self.out.add(
                    "parameter_made_optional", path, method, target, False,
                    f"{location} parameter {name} became optional",
                )
            self._compare_schema(
                path, method, target,
                _schema_of(base[key]),
                _schema_of(cand[key]),
                _REQUEST,
            )

    # -- request body and responses -----------------------------------------

    def _compare_request_body(
        self, path: str, method: str, base_op: Mapping, cand_op: Mapping
    ) -> None:
        base_body = _resolve_in(self.docs["base"], base_op.get("requestBody"))
        cand_body = _resolve_in(self.docs["candidate"], cand_op.get("requestBody"))
        if base_body is None and cand_body is None:
            return
        target = "requestBody"
        if cand_body is None:
            self.out.add(
                "request_body_removed", path, method, target, True,
                "request body was removed",
            )
            return
        if base_body is None:
            required = bool(cand_body.get("required", False))
            self.out.add(
                "request_body_added", path, method, target, required,
                "request body was added" + (" as required" if required else " as optional"),
            )
            return
        req_base = bool(base_body.get("required", False))
        req_cand = bool(cand_body.get("required", False))
        if req_cand and not req_base:
            self.out.add(
                "request_body_made_required", path, method, target, True,
                "request body became required",
            )
        elif req_base and not req_cand:
            self.out.add(
                "request_body_made_optional", path, method, target, False,
                "request body became optional",
            )
        self._compare_content(
            path, method, target,
            base_body.get("content"), cand_body.get("content"), _REQUEST,
        )

    def _compare_responses(
        self, path: str, method: str, base_op: Mapping, cand_op: Mapping
    ) -> None:
        base_resp = self._responses("base", base_op)
        cand_resp = self._responses("candidate", cand_op)
        for code in sorted(set(base_resp) | set(cand_resp)):
            target = f"responses.{code}"
            if code not in cand_resp:
                self.out.add(
                    "response_status_removed", path, method, target, True,
                    f"response status {code} was removed",
                )
                continue
            if code not in base_resp:
                self.out.add(
                    "response_status_added", path, method, target, False,
                    f"response status {code} was added",
                )
                continue
            self._compare_content(
                path, method, target,
                base_resp[code].get("content"), cand_resp[code].get("content"), _RESPONSE,
            )

    def _responses(self, side: str, op: Mapping) -> dict[str, Mapping]:
        responses = op.get("responses") or {}
        if not isinstance(responses, Mapping):
            raise ValueError(f"{side} document has non-mapping 'responses'")
        out = {}
        for code, raw in responses.items():
            resp = _resolve_in(self.docs[side], raw) or {}
            out[str(code)] = resp if isinstance(resp, Mapping) else {}
        return out

    def _compare_content(
        self,
        path: str,
        method: str,
        target: str,
        base_content: Mapping | None,
        cand_content: Mapping | None,
        direction: str,
    ) -> None:
        base_content = base_content or {}
        cand_content = cand_content or {}
        for media in sorted(set(base_content) | set(cand_content)):
            sub = f"{target}.{media}"
            if media not in cand_content:
                self.out.add(
                    "media_type_removed", path, method, sub, True,
                    f"media type {media} was removed",
                )
            elif media not in base_content:
                self.out.add(
                    "media_type_added", path, method, sub, False,
                    f"media type {media} was added",
                )
            else:
                self._compare_schema(
                    path, method, sub,
                    _media_schema(self.docs["base"], base_content[media]),
                    _media_schema(self.docs["candidate"], cand_content[media]),
                    direction,
                )

    # -- schemas -------------------------------------------------------------

    def _compare_schema(
        self,
        path: str,
        method: str,
        target: str,
        base: object,
        cand: object,
        direction: str,
        seen: frozenset = frozenset(),
    ) -> None:
        base_raw, cand_raw = base, cand
        base = self._resolve_schema("base", base)
        cand = self._resolve_schema("candidate", cand)
        key = (_ref_of(base_raw), _ref_of(cand_raw))
        if key != (None, None):
            if key in seen:
                return
            seen = seen | {key}
        if not isinstance(base, Mapping) or not isinstance(cand, Mapping):
            return

        self._compare_type(path, method, target, base, cand)
        self._compare_enum(path, method, target, base, cand)
        self._compare_properties(path, method, target, base, cand, direction, seen)

        base_items = base.get("items")
        cand_items = cand.get("items")
        if isinstance(base_items, Mapping) and isinstance(cand_items, Mapping):
            self._compare_schema(
                path, method, f"{target}[]", base_items, cand_items, direction, seen,
            )

    def _resolve_schema(self, side: str, node: object) -> object:
        return _resolve_in(self.docs[side], node) if node is not None else {}

    def _compare_type(
        self, path: str, method: str, target: str, base: Mapping, cand: Mapping
    ) -> None:
        if "type" in base and "type" in cand and base["type"] != cand["type"]:
            self.out.add(
                "type_changed", path, method, target, True,
                f"type changed from {base['type']} to {cand['type']}",
            )

    def _compare_enum(
        self, path: str, method: str, target: str, base: Mapping, cand: Mapping
    ) -> None:
        base_enum = base.get("enum")
        cand_enum = cand.get("enum")
        if base_enum is None and cand_enum is None:
            return
        if base_enum is None:
            self.out.add(
                "enum_added", path, method, target, True,
                f"enum added: values {_fmt(cand_enum)}",
            )
            return
        if cand_enum is None:
            self.out.add(
                "enum_removed", path, method, target, False,
                "enum removed: all values allowed",
            )
            return
        removed = [v for v in base_enum if not _contains(cand_enum, v)]
        added = [v for v in cand_enum if not _contains(base_enum, v)]
        if removed:
            self.out.add(
                "enum_narrowed", path, method, target, True,
                f"enum values removed: {_fmt(removed)}",
            )
        if added:
            self.out.add(
                "enum_widened", path, method, target, False,
                f"enum values added: {_fmt(added)}",
            )

    def _compare_properties(
        self,
        path: str,
        method: str,
        target: str,
        base: Mapping,
        cand: Mapping,
        direction: str,
        seen: frozenset,
    ) -> None:
        base_props = _mapping(base.get("properties"))
        cand_props = _mapping(cand.get("properties"))
        base_req = _required_set(base.get("required"))
        cand_req = _required_set(cand.get("required"))
        for name in sorted(set(base_props) | set(cand_props) | base_req | cand_req):
            sub = f"{target}.{name}"
            in_base = name in base_props
            in_cand = name in cand_props
            if in_base and not in_cand:
                if direction == _RESPONSE:
                    self.out.add(
                        "response_property_removed", path, method, sub, True,
                        f"response property {name} was removed",
                    )
                else:
                    self.out.add(
                        "request_field_removed", path, method, sub, False,
                        f"request field {name} was removed",
                    )
                continue
            if in_cand and not in_base:
                if direction == _RESPONSE:
                    self.out.add(
                        "response_property_added", path, method, sub, False,
                        f"response property {name} was added",
                    )
                elif name in cand_req:
                    self.out.add(
                        "request_field_added_required", path, method, sub, True,
                        f"required request field {name} was added",
                    )
                else:
                    self.out.add(
                        "request_field_added_optional", path, method, sub, False,
                        f"optional request field {name} was added",
                    )
                continue
            if direction == _REQUEST:
                if name in cand_req and name not in base_req:
                    self.out.add(
                        "request_field_made_required", path, method, sub, True,
                        f"request field {name} became required",
                    )
                elif name in base_req and name not in cand_req:
                    self.out.add(
                        "request_field_made_optional", path, method, sub, False,
                        f"request field {name} became optional",
                    )
            if in_base and in_cand:
                self._compare_schema(
                    path, method, sub, base_props[name], cand_props[name], direction, seen,
                )


def _lookup(doc: Mapping, ref: str) -> object:
    if not ref.startswith("#/"):
        raise ValueError(f"only local $ref pointers are supported: {ref}")
    node: object = doc
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or part not in node:
            raise ValueError(f"unresolvable $ref: {ref}")
        node = node[part]
    return node


def _resolve_in(doc: Mapping, node: object) -> object:
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if ref in seen:
            raise ValueError(f"circular $ref chain at {ref}")
        seen.add(ref)
        node = _lookup(doc, ref)
    return node


def _ref_of(node: object) -> str | None:
    if isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        return node["$ref"]
    return None


def _schema_of(param: Mapping) -> object:
    schema = param.get("schema")
    return schema if isinstance(schema, Mapping) else {}


def _media_schema(doc: Mapping, media: object) -> object:
    media = _resolve_in(doc, media) or {}
    schema = media.get("schema") if isinstance(media, Mapping) else None
    return schema if isinstance(schema, Mapping) else {}


def _param_required(location: str, param: Mapping) -> bool:
    return location == "path" or bool(param.get("required", False))


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _required_set(value: object) -> set[str]:
    if isinstance(value, (list, tuple)):
        return {str(v) for v in value}
    return set()


def _contains(values: object, value: object) -> bool:
    return any(_same(value, other) for other in values)


def _same(a: object, b: object) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return a == b


def _fmt(values: list) -> str:
    return ", ".join(repr(v) for v in values)
