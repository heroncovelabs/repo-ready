"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks the ``paths`` of a *base*
and a *candidate* document and returns a :class:`DiffResult` holding one
:class:`ChangeRecord` per difference, breaking or not, plus the gate verdict
``has_breaking_changes``.

Compared, per path and HTTP method:

* paths and methods (added / removed);
* parameters, merged from path-level and operation-level declarations and
  identified by ``(in, name)``: added, removed, became required / optional,
  type and enum changes;
* ``requestBody``: added, removed, required flag, media types and schema;
* response status codes, their media types and their schema.

Schemas are compared recursively through ``properties``, ``items`` and
``enum``/``type``.  Local ``$ref`` pointers (``#/components/...``) are
resolved in the document they came from; a schema that refers back to a
pair already being compared is not descended into again.

Classification (``breaking`` is True for the rows marked B):

=====================================  ==========  ==========
change                                 request     response
=====================================  ==========  ==========
path or method removed                 B           B
path or method added                   -           -
status code removed / added            n/a         B / -
media type removed / added             B / -       B / -
parameter added, required              B           n/a
parameter added, optional              -           n/a
parameter removed                      -           n/a
parameter became required / optional   B / -       n/a
requestBody required / optional        B / -       n/a
requestBody added required / optional  B / -       n/a
field added, required / optional       B / -       - / -
field removed                          -           B
field became required / optional       B / -       - / B
type changed                           B           B
enum added (none before)               B           B
enum removed (none after)              -           -
enum narrowed (values removed)         B           B
enum widened (values added)            -           -
=====================================  ==========  ==========

Changes are returned sorted by path, method (path-level first, then
:data:`HTTP_METHODS` order), location, kind and message, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "ChangeRecord",
    "DiffResult",
    "HTTP_METHODS",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``method`` is the lower-case HTTP method, or ``None`` for path-level
    changes.  ``location`` names the element inside the path and method,
    for example ``parameters/query/limit``, ``requestBody/application/json/a/b``
    or ``responses/200/application/json/name``.  ``breaking`` is the verdict
    for this single change.
    """

    path: str
    method: str | None
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffResult:
    """All changes between two documents plus the gate verdict.

    ``changes`` is sorted; ``has_breaking_changes`` is True when at least one
    change in ``changes`` is breaking.
    """

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)


def _load(document: object, label: str) -> Mapping:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return document


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers in ``document`` starting at ``node``."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[token]
        node = target
    return node


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def _enum_text(values: list) -> str:
    return ", ".join(sorted(json.dumps(value, sort_keys=True) for value in values))


class _Differ:
    """Collects change records for one pair of documents."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []
        self.path = ""
        self.method: str | None = None

    def emit(self, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(
            ChangeRecord(self.path, self.method, location, kind, breaking, message)
        )

    # -- paths and operations -------------------------------------------

    def compare_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"), "base 'paths'")
        cand_paths = _mapping(self.candidate.get("paths"), "candidate 'paths'")
        for path in sorted(set(base_paths) | set(cand_paths)):
            self.path, self.method = path, None
            if path not in cand_paths:
                self.emit("", "path_removed", True, f"path {path} was removed")
                continue
            if path not in base_paths:
                self.emit("", "path_added", False, f"path {path} was added")
                continue
            base_item = _mapping(base_paths[path], f"base path {path}")
            cand_item = _mapping(cand_paths[path], f"candidate path {path}")
            self.compare_path_item(base_item, cand_item)

    def compare_path_item(self, base_item: Mapping, cand_item: Mapping) -> None:
        base_ops = self._operations(base_item)
        cand_ops = self._operations(cand_item)
        base_shared = self._parameters(base_item.get("parameters"), self.base, "base")
        cand_shared = self._parameters(cand_item.get("parameters"), self.candidate, "candidate")
        for method in sorted(set(base_ops) | set(cand_ops), key=_METHOD_ORDER.__getitem__):
            self.method = method
            if method not in cand_ops:
                self.emit("", "method_removed", True, f"operation {method.upper()} was removed")
                continue
            if method not in base_ops:
                self.emit("", "method_added", False, f"operation {method.upper()} was added")
                continue
            base_op, cand_op = base_ops[method], cand_ops[method]
            base_params = {**base_shared, **self._parameters(
                base_op.get("parameters"), self.base, "base")}
            cand_params = {**cand_shared, **self._parameters(
                cand_op.get("parameters"), self.candidate, "candidate")}
            self.compare_parameters(base_params, cand_params)
            self.compare_request_body(base_op, cand_op)
            self.compare_responses(base_op, cand_op)
        self.method = None

    def _operations(self, item: Mapping) -> dict[str, Mapping]:
        operations: dict[str, Mapping] = {}
        for method in HTTP_METHODS:
            if method in item:
                operations[method] = _mapping(item[method], f"operation {method}")
        return operations

    def _parameters(self, declared: object, document: Mapping, side: str) -> dict:
        """Map each ``(in, name)`` of a parameter list to ``(required, schema, document)``."""
        if declared is None:
            return {}
        if not isinstance(declared, list):
            raise ValueError(f"{side} 'parameters' must be an array")
        result: dict = {}
        for entry in declared:
            parameter = _resolve(document, entry, f"{side} parameter")
            if not isinstance(parameter, Mapping):
                raise ValueError(f"{side} parameter must be an object")
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"{side} parameter needs string 'name' and 'in'")
            required = location == "path" or parameter.get("required") is True
            result[(location, name)] = (required, parameter.get("schema"), document)
        return result

    def compare_parameters(self, base: dict, cand: dict) -> None:
        for key in sorted(set(base) | set(cand)):
            location_in, name = key
            where = f"parameters/{location_in}/{name}"
            if key not in cand:
                self.emit(where, "parameter_removed", False,
                          f"{location_in} parameter {name} was removed")
                continue
            if key not in base:
                required = cand[key][0]
                self.emit(where, "parameter_added", required,
                          f"{location_in} parameter {name} was added"
                          + (" as required" if required else " as optional"))
                continue
            base_req, base_schema, base_doc = base[key]
            cand_req, cand_schema, cand_doc = cand[key]
            if base_req != cand_req:
                if cand_req:
                    self.emit(where, "parameter_required", True,
                              f"{location_in} parameter {name} became required")
                else:
                    self.emit(where, "parameter_optional", False,
                              f"{location_in} parameter {name} became optional")
            if base_schema is not None and cand_schema is not None:
                self.compare_schema(where, base_doc, base_schema, cand_doc, cand_schema,
                                    request=True, stack=frozenset())

    def compare_request_body(self, base_op: Mapping, cand_op: Mapping) -> None:
        base_body = _resolve(self.base, base_op.get("requestBody"), "base requestBody")
        cand_body = _resolve(self.candidate, cand_op.get("requestBody"), "candidate requestBody")
        if base_body is None and cand_body is None:
            return
        if base_body is None:
            required = _mapping(cand_body, "candidate requestBody").get("required") is True
            self.emit("requestBody", "request_body_added", required,
                      "request body was added" + (" as required" if required else ""))
            return
        if cand_body is None:
            self.emit("requestBody", "request_body_removed", False, "request body was removed")
            return
        base_body = _mapping(base_body, "base requestBody")
        cand_body = _mapping(cand_body, "candidate requestBody")
        base_req = base_body.get("required") is True
        cand_req = cand_body.get("required") is True
        if base_req != cand_req:
            if cand_req:
                self.emit("requestBody", "request_body_required", True,
                          "request body became required")
            else:
                self.emit("requestBody", "request_body_optional", False,
                          "request body became optional")
        self.compare_content("requestBody", base_body, cand_body, request=True)

    def compare_responses(self, base_op: Mapping, cand_op: Mapping) -> None:
        base_resp = _mapping(base_op.get("responses"), "base responses")
        cand_resp = _mapping(cand_op.get("responses"), "candidate responses")
        for status in sorted(set(base_resp) | set(cand_resp), key=str):
            where = f"responses/{status}"
            if status not in cand_resp:
                self.emit(where, "status_removed", True, f"response {status} was removed")
                continue
            if status not in base_resp:
                self.emit(where, "status_added", False, f"response {status} was added")
                continue
            base_r = _resolve(self.base, base_resp[status], f"base response {status}")
            cand_r = _resolve(self.candidate, cand_resp[status], f"candidate response {status}")
            self.compare_content(where, _mapping(base_r, "base response"),
                                 _mapping(cand_r, "candidate response"), request=False)

    def compare_content(self, where: str, base: Mapping, cand: Mapping, request: bool) -> None:
        base_content = _mapping(base.get("content"), f"base {where} content")
        cand_content = _mapping(cand.get("content"), f"candidate {where} content")
        for media in sorted(set(base_content) | set(cand_content)):
            location = f"{where}/{media}"
            if media not in cand_content:
                self.emit(location, "media_type_removed", True, f"media type {media} was removed")
                continue
            if media not in base_content:
                self.emit(location, "media_type_added", False, f"media type {media} was added")
                continue
            base_media = _mapping(base_content[media], f"base {location}")
            cand_media = _mapping(cand_content[media], f"candidate {location}")
            base_schema = base_media.get("schema")
            cand_schema = cand_media.get("schema")
            if base_schema is not None and cand_schema is not None:
                self.compare_schema(location, self.base, base_schema, self.candidate,
                                    cand_schema, request=request, stack=frozenset())

    # -- schemas --------------------------------------------------------

    def compare_schema(self, location: str, base_doc: Mapping, base_node: object,
                       cand_doc: Mapping, cand_node: object, request: bool,
                       stack: frozenset) -> None:
        base = _resolve(base_doc, base_node, f"base {location}")
        cand = _resolve(cand_doc, cand_node, f"candidate {location}")
        if not isinstance(base, Mapping) or not isinstance(cand, Mapping):
            return
        pair = (id(base), id(cand))
        if pair in stack:
            return
        stack = stack | {pair}

        if base.get("type") != cand.get("type"):
            self.emit(location, "type_changed", True,
                      f"type changed from {base.get('type')!r} to {cand.get('type')!r}")
        self.compare_enum(location, base.get("enum"), cand.get("enum"))

        base_props = _mapping(base.get("properties"), f"base {location} properties")
        cand_props = _mapping(cand.get("properties"), f"candidate {location} properties")
        base_required = set(base.get("required") or [])
        cand_required = set(cand.get("required") or [])
        for name in sorted(set(base_props) | set(cand_props)):
            child = f"{location}/{name}"
            if name not in cand_props:
                # Clients of a response rely on the property; a request sender
                # merely stops sending it.
                self.emit(child, "field_removed", not request,
                          f"field {name} was removed")
                continue
            if name not in base_props:
                required = name in cand_required
                self.emit(child, "field_added", request and required,
                          f"field {name} was added" + (" as required" if required else ""))
                continue
            base_req, cand_req = name in base_required, name in cand_required
            if base_req != cand_req:
                if cand_req:
                    self.emit(child, "field_required", request,
                              f"field {name} became required")
                else:
                    self.emit(child, "field_optional", not request,
                              f"field {name} became optional")
            self.compare_schema(child, base_doc, base_props[name], cand_doc,
                                cand_props[name], request, stack)

        if "items" in base and "items" in cand:
            self.compare_schema(f"{location}/[]", base_doc, base["items"], cand_doc,
                                cand["items"], request, stack)

    def compare_enum(self, location: str, base_values: object, cand_values: object) -> None:
        if base_values is None and cand_values is None:
            return
        if base_values is None:
            # A value set where any value was accepted or returned before.
            self.emit(location, "enum_added", True,
                      f"enum added: {_enum_text(list(cand_values))}")
            return
        if cand_values is None:
            self.emit(location, "enum_removed", False, "enum removed")
            return
        base_list, cand_list = list(base_values), list(cand_values)
        removed = [value for value in base_list if value not in cand_list]
        added = [value for value in cand_list if value not in base_list]
        if removed:
            self.emit(location, "enum_narrowed", True,
                      f"enum values removed: {_enum_text(removed)}")
        if added:
            self.emit(location, "enum_widened", False,
                      f"enum values added: {_enum_text(added)}")


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare two OpenAPI 3.x documents and classify their differences.

    Args:
        base: The current document, as a mapping (for example from ``json.loads``).
        candidate: The proposed document, as a mapping.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted and whose
        ``has_breaking_changes`` is True when any change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a section is malformed or a ``$ref`` is not local,
            cannot be resolved, or is circular.
    """
    base_doc = _load(base, "base")
    cand_doc = _load(candidate, "candidate")
    differ = _Differ(base_doc, cand_doc)
    differ.compare_paths()
    changes = tuple(sorted(differ.changes, key=_sort_key))
    return DiffResult(changes, any(change.breaking for change in changes))
