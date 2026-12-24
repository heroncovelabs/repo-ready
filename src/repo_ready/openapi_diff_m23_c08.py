"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a base
and a candidate document and returns an :class:`OpenApiDiffReport` holding one
:class:`OpenApiChange` per difference, plus the gate verdict
:attr:`OpenApiDiffReport.has_breaking_changes`.

Compared:

* paths and HTTP methods (operations);
* parameters, keyed by ``(in, name)``, with path-level parameters overridden
  by operation-level ones.  A parameter is required when ``required`` is
  ``true`` or when it is a path parameter;
* request body schemas, per media type;
* response status codes, and response schemas per media type.

Schemas are walked through ``properties``, ``items`` and
``additionalProperties``.  ``$ref`` pointers to local components are resolved
on each side against that side's own document.  The combinators (``allOf``,
``oneOf``, ...) are not expanded.

Classification (see :data:`BREAKING_KINDS`):

``endpoint_removed`` (breaking) / ``endpoint_added`` (compatible)
    A path or method exists on one side only.
``required_parameter_added`` (breaking) / ``parameter_added`` (compatible)
    A parameter is new and required, or an existing one became required.
    A new optional parameter is compatible.
``parameter_removed`` (compatible)
    A parameter is gone.
``request_field_required`` (breaking) / ``request_field_added`` (compatible)
    A request schema field became required, or a new optional field appeared.
``request_field_removed`` (compatible)
    A request schema field is gone.
``enum_narrowed`` (breaking) / ``enum_widened`` (compatible)
    An ``enum`` lost values or was introduced; or gained values or was dropped.
``response_status_removed`` (breaking) / ``response_status_added`` (compatible)
    A response status code is gone or new.
``response_property_removed`` (breaking) / ``response_property_added`` (compatible)
    A response schema property is gone or new.

Changes are sorted by path, then method in :data:`HTTP_METHODS` order, then
location, then kind in :data:`CHANGE_KINDS` order, then message, so the
result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi",
]

#: Every kind of change, in the order used for sorting.
CHANGE_KINDS = (
    "endpoint_removed",
    "endpoint_added",
    "required_parameter_added",
    "parameter_added",
    "parameter_removed",
    "request_field_required",
    "request_field_added",
    "request_field_removed",
    "enum_narrowed",
    "enum_widened",
    "response_status_removed",
    "response_status_added",
    "response_property_removed",
    "response_property_added",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Kinds that break clients written against the base document.
BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "required_parameter_added",
        "request_field_required",
        "enum_narrowed",
        "response_status_removed",
        "response_property_removed",
    }
)

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_MAX_DEPTH = 32


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` when the path has no
    operations.  ``location`` names the parameter, request or response part
    and the schema field path, and is empty for endpoint changes.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """All changes between two documents plus the gate verdict."""

    changes: tuple[OpenApiChange, ...] = ()

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def compare_openapi(base: object, candidate: object) -> OpenApiDiffReport:
    """Compare ``candidate`` against ``base`` and classify every change.

    Both arguments must be mappings (OpenAPI documents as loaded from JSON or
    YAML).  Raises :class:`TypeError` otherwise.
    """
    base_doc = _document(base, "base")
    candidate_doc = _document(candidate, "candidate")
    changes = _Differ(base_doc, candidate_doc).run()
    return OpenApiDiffReport(changes=tuple(sorted(changes, key=_sort_key)))


def _document(document: object, label: str) -> Mapping:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} document must be a mapping, not {type(document).__name__}")
    return document


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, -1) if change.method else -1,
        change.location,
        _KIND_ORDER[change.kind],
        change.message,
    )


def _resolve(root: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers from ``node``; non-mappings become ``{}``."""
    hops = 0
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str) and hops < _MAX_DEPTH:
        ref = node["$ref"]
        if not ref.startswith("#/"):
            return {}
        target: object = root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(target, Mapping) and part in target:
                target = target[part]
            else:
                return {}
        node = target
        hops += 1
    return node if isinstance(node, Mapping) else {}


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _paths(document: Mapping, label: str) -> Mapping:
    paths = document.get("paths")
    if paths is None:
        return {}
    if not isinstance(paths, Mapping):
        raise TypeError(f"{label} paths must be a mapping, not {type(paths).__name__}")
    return paths


def _names(value: object) -> set[str]:
    return {item for item in value if isinstance(item, str)} if isinstance(value, list) else set()


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _schema_of(content: Mapping, media: str) -> object:
    entry = _mapping(content.get(media))
    return entry.get("schema", {})


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []
        self._active: set[tuple[int, int]] = set()

    def _add(self, kind: str, path: str, method: str | None, location: str, message: str) -> None:
        self.changes.append(
            OpenApiChange(
                kind=kind,
                breaking=kind in BREAKING_KINDS,
                path=path,
                method=method,
                location=location,
                message=message,
            )
        )

    def run(self) -> list[OpenApiChange]:
        base_paths = _paths(self.base, "base")
        cand_paths = _paths(self.candidate, "candidate")
        for path in sorted(set(base_paths) | set(cand_paths)):
            base_item = _resolve(self.base, base_paths.get(path))
            cand_item = _resolve(self.candidate, cand_paths.get(path))
            base_ops = _operations(self.base, base_item)
            cand_ops = _operations(self.candidate, cand_item)
            if path not in cand_paths:
                for method in _methods_or_none(base_ops):
                    self._add("endpoint_removed", path, method, "", f"{_label(method)} removed")
                continue
            if path not in base_paths:
                for method in _methods_or_none(cand_ops):
                    self._add("endpoint_added", path, method, "", f"{_label(method)} added")
                continue
            for method in sorted(set(base_ops) | set(cand_ops), key=_METHOD_ORDER.get):
                if method not in cand_ops:
                    self._add("endpoint_removed", path, method, "", f"{_label(method)} removed")
                elif method not in base_ops:
                    self._add("endpoint_added", path, method, "", f"{_label(method)} added")
                else:
                    self._operation(
                        (path, method),
                        base_item,
                        cand_item,
                        base_ops[method],
                        cand_ops[method],
                    )
        return self.changes

    def _operation(
        self,
        ctx: tuple[str, str],
        base_item: Mapping,
        cand_item: Mapping,
        base_op: Mapping,
        cand_op: Mapping,
    ) -> None:
        path, method = ctx
        base_params = _parameters(self.base, base_item, base_op)
        cand_params = _parameters(self.candidate, cand_item, cand_op)
        for key in sorted(set(base_params) | set(cand_params)):
            location, where = f"parameter {key[0]}:{key[1]}", f"{key[0]} parameter {key[1]}"
            if key not in base_params:
                if _is_required(cand_params[key]):
                    self._add("required_parameter_added", path, method, location,
                              f"{where} added as required")
                else:
                    self._add("parameter_added", path, method, location, f"{where} added")
            elif key not in cand_params:
                self._add("parameter_removed", path, method, location, f"{where} removed")
            else:
                base_p, cand_p = base_params[key], cand_params[key]
                if not _is_required(base_p) and _is_required(cand_p):
                    self._add("required_parameter_added", path, method, location,
                              f"{where} became required")
                self._schema(ctx, base_p.get("schema", {}), cand_p.get("schema", {}),
                             location, False)

        base_bodies = _mapping(_resolve(self.base, base_op.get("requestBody")).get("content"))
        cand_bodies = _mapping(_resolve(self.candidate, cand_op.get("requestBody")).get("content"))
        for media in sorted(set(base_bodies) | set(cand_bodies)):
            self._schema(ctx, _schema_of(base_bodies, media), _schema_of(cand_bodies, media),
                         f"request {media}", True)

        base_resp = _mapping(base_op.get("responses"))
        cand_resp = _mapping(cand_op.get("responses"))
        for status in sorted(set(base_resp) | set(cand_resp), key=str):
            if status not in cand_resp:
                self._add("response_status_removed", path, method, f"response {status}",
                          f"response {status} removed")
                continue
            if status not in base_resp:
                self._add("response_status_added", path, method, f"response {status}",
                          f"response {status} added")
                continue
            base_content = _mapping(_resolve(self.base, base_resp[status]).get("content"))
            cand_content = _mapping(_resolve(self.candidate, cand_resp[status]).get("content"))
            for media in sorted(set(base_content) | set(cand_content)):
                self._schema(ctx, _schema_of(base_content, media), _schema_of(cand_content, media),
                             f"response {status} {media}", False)

    def _schema(
        self,
        ctx: tuple[str, str],
        base_raw: object,
        cand_raw: object,
        where: str,
        is_request: bool,
    ) -> None:
        base = _resolve(self.base, base_raw)
        cand = _resolve(self.candidate, cand_raw)
        # A schema pair already being compared higher up (a cyclic $ref) is not walked again.
        key = (id(base), id(cand))
        if key in self._active:
            return
        self._active.add(key)
        try:
            self._compare_schema(ctx, base, cand, where, is_request)
        finally:
            self._active.discard(key)

    def _compare_schema(
        self,
        ctx: tuple[str, str],
        base: Mapping,
        cand: Mapping,
        where: str,
        is_request: bool,
    ) -> None:
        path, method = ctx
        base_enum, cand_enum = base.get("enum"), cand.get("enum")
        if isinstance(base_enum, list) or isinstance(cand_enum, list):
            if not isinstance(base_enum, list):
                self._add("enum_narrowed", path, method, where, f"{where} enum introduced")
            elif not isinstance(cand_enum, list):
                self._add("enum_widened", path, method, where, f"{where} enum removed")
            else:
                removed = [value for value in base_enum if value not in cand_enum]
                added = [value for value in cand_enum if value not in base_enum]
                if removed:
                    self._add("enum_narrowed", path, method, where,
                              f"{where} enum lost values {removed!r}")
                if added:
                    self._add("enum_widened", path, method, where,
                              f"{where} enum gained values {added!r}")

        base_props = _mapping(base.get("properties"))
        cand_props = _mapping(cand.get("properties"))
        base_required = _names(base.get("required"))
        cand_required = _names(cand.get("required"))
        for name in sorted(set(base_props) | set(cand_props)):
            field = f"{where}.properties.{name}"
            if name not in cand_props:
                if is_request:
                    self._add("request_field_removed", path, method, field,
                              f"{where} field {name} removed")
                else:
                    self._add("response_property_removed", path, method, field,
                              f"{where} property {name} removed")
            elif name not in base_props:
                if not is_request:
                    self._add("response_property_added", path, method, field,
                              f"{where} property {name} added")
                elif name not in cand_required:
                    self._add("request_field_added", path, method, field,
                              f"{where} field {name} added")
            else:
                self._schema(ctx, base_props[name], cand_props[name], field, is_request)

        if is_request:
            for name in sorted(cand_required - base_required):
                self._add("request_field_required", path, method,
                          f"{where}.properties.{name}", f"{where} field {name} became required")

        for keyword in ("items", "additionalProperties"):
            base_sub, cand_sub = base.get(keyword), cand.get(keyword)
            if isinstance(base_sub, Mapping) and isinstance(cand_sub, Mapping):
                self._schema(ctx, base_sub, cand_sub, f"{where}.{keyword}", is_request)


def _operations(root: Mapping, item: Mapping) -> dict[str, Mapping]:
    ops = {}
    for method in HTTP_METHODS:
        if isinstance(item.get(method), Mapping):
            ops[method] = _resolve(root, item[method])
    return ops


def _methods_or_none(ops: Mapping) -> list[str | None]:
    return sorted(ops, key=_METHOD_ORDER.get) or [None]


def _label(method: str | None) -> str:
    return f"{method.upper()} operation" if method else "path"


def _parameters(root: Mapping, item: Mapping, op: Mapping) -> dict[tuple[str, str], Mapping]:
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (item.get("parameters"), op.get("parameters")):
        if not isinstance(source, list):
            continue
        for raw in source:
            parameter = _resolve(root, raw)
            if "name" in parameter and "in" in parameter:
                merged[(str(parameter["in"]), str(parameter["name"]))] = parameter
    return merged
