"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a base
and a candidate document and returns a :class:`DiffReport` holding one
:class:`ChangeRecord` per difference, sorted deterministically, plus the gate
verdict :attr:`DiffReport.has_breaking_changes`.

Only a subset of OpenAPI is interpreted:

* paths and HTTP methods (``path_removed``, ``method_removed`` are breaking;
  ``path_added``, ``method_added`` are not);
* parameters, merged from path-level and operation-level ``parameters`` and
  identified by ``(in, name)``; local ``$ref`` pointers are resolved;
* request bodies and responses, keyed by status code;
* schemas: ``type``, ``enum``, ``properties``, ``required`` and ``items``,
  recursing into nested objects and arrays.  ``allOf``/``oneOf``/``anyOf`` are
  not interpreted.

Direction matters for schemas.  A *request* schema is what clients send, a
*response* schema is what clients receive, and the same change can be
breaking in one and harmless in the other.  The rules are:

================================  ==========  ============
change                            request     response
================================  ==========  ============
property added, optional          no          no
property added, required          **yes**     no
property removed                  no          **yes**
property optional -> required     **yes**     no
property required -> optional     no          **yes**
type changed                      **yes**     **yes**
enum value removed (narrowed)     **yes**     **yes**
enum constraint added             **yes**     **yes**
enum value added                  no          no
enum constraint removed           no          no
================================  ==========  ============

Parameters follow the request rules: a parameter added required, one that
became required, or one whose schema narrowed is breaking; a removed or
optional-added parameter, or one that became optional, is not.  A request body
or response media type that disappears is breaking, and a status code that
disappears is breaking.  Everything else (added paths, methods, status codes,
media types, optional request body) is non-breaking.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "DiffReport",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``method``, ``status``, ``location`` and ``name`` are ``None`` when they do
    not apply.  ``field`` is the dotted schema location inside the request or
    response body (``"address.zip"``, ``"tags[]"``), empty for the top level.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    status: str | None
    location: str | None
    name: str | None
    field: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """All changes between two documents, in deterministic order."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """The gate verdict: ``True`` when at least one change is breaking."""
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


@dataclass(frozen=True)
class _Site:
    """Where a change happens; used to build the :class:`ChangeRecord`."""

    path: str
    method: str | None = None
    status: str | None = None
    location: str | None = None
    name: str | None = None


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(document).__name__}")
    return document


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    return node


class _Comparator:
    """Walks both documents and accumulates :class:`ChangeRecord` objects."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self._docs = {"base": base, "candidate": candidate}
        self._changes: list[ChangeRecord] = []
        # Pairs of schema objects currently being compared, to stop on $ref cycles.
        self._active: set[tuple[int, int]] = set()

    # -- helpers -----------------------------------------------------------

    def _resolve(self, side: str, node: object) -> object:
        return _resolve(self._docs[side], node, side)

    def _emit(
        self,
        site: _Site,
        kind: str,
        breaking: bool,
        message: str,
        field: str = "",
    ) -> None:
        self._changes.append(
            ChangeRecord(
                kind=kind,
                breaking=breaking,
                path=site.path,
                method=site.method,
                status=site.status,
                location=site.location,
                name=site.name,
                field=field,
                message=message,
            )
        )

    # -- top level ---------------------------------------------------------

    def run(self) -> tuple[ChangeRecord, ...]:
        base_paths = _mapping(self._docs["base"].get("paths"), "base 'paths'")
        cand_paths = _mapping(self._docs["candidate"].get("paths"), "candidate 'paths'")
        for path in sorted(set(base_paths) | set(cand_paths)):
            site = _Site(path)
            if path not in cand_paths:
                self._emit(site, "path_removed", True, f"path {path} was removed")
                continue
            if path not in base_paths:
                self._emit(site, "path_added", False, f"path {path} was added")
                continue
            base_item = _mapping(base_paths[path], f"base path {path}")
            cand_item = _mapping(cand_paths[path], f"candidate path {path}")
            self._diff_path_item(path, base_item, cand_item)
        return tuple(sorted(self._changes, key=_sort_key))

    def _diff_path_item(self, path: str, base_item: Mapping, cand_item: Mapping) -> None:
        for method in HTTP_METHODS:
            site = _Site(path, method=method)
            in_base = method in base_item
            in_cand = method in cand_item
            if in_base and not in_cand:
                self._emit(site, "method_removed", True, f"{method.upper()} {path} was removed")
            elif in_cand and not in_base:
                self._emit(site, "method_added", False, f"{method.upper()} {path} was added")
            elif in_base and in_cand:
                self._diff_operation(
                    site,
                    _mapping(base_item[method], f"base {method.upper()} {path}"),
                    _mapping(cand_item[method], f"candidate {method.upper()} {path}"),
                    base_item,
                    cand_item,
                )

    def _diff_operation(
        self,
        site: _Site,
        base_op: Mapping,
        cand_op: Mapping,
        base_item: Mapping,
        cand_item: Mapping,
    ) -> None:
        self._diff_parameters(
            site,
            self._effective_parameters("base", base_item, base_op),
            self._effective_parameters("candidate", cand_item, cand_op),
        )
        self._diff_request_body(site, base_op.get("requestBody"), cand_op.get("requestBody"))
        self._diff_responses(site, base_op.get("responses"), cand_op.get("responses"))

    # -- parameters --------------------------------------------------------

    def _effective_parameters(self, side: str, item: Mapping, operation: Mapping) -> dict:
        """Map ``(in, name)`` to the parameter object, operation overriding path level."""
        result: dict[tuple[str, str], Mapping] = {}
        for source in (item.get("parameters"), operation.get("parameters")):
            if source is None:
                continue
            if not isinstance(source, list):
                raise ValueError(f"{side}: 'parameters' must be an array")
            for entry in source:
                parameter = _mapping(self._resolve(side, entry), f"{side} parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{side}: parameter needs string 'name' and 'in'")
                result[(location, name)] = parameter
        return result

    @staticmethod
    def _parameter_required(parameter: Mapping) -> bool:
        return parameter.get("in") == "path" or parameter.get("required") is True

    def _diff_parameters(self, site: _Site, base: dict, cand: dict) -> None:
        for location, name in sorted(set(base) | set(cand)):
            where = _Site(site.path, site.method, None, location, name)
            if (location, name) not in cand:
                self._emit(where, "parameter_removed", False,
                           f"{location} parameter {name} was removed")
                continue
            cand_param = cand[(location, name)]
            if (location, name) not in base:
                if self._parameter_required(cand_param):
                    self._emit(where, "required_parameter_added", True,
                               f"required {location} parameter {name} was added")
                else:
                    self._emit(where, "optional_parameter_added", False,
                               f"optional {location} parameter {name} was added")
                continue
            base_param = base[(location, name)]
            was, now = self._parameter_required(base_param), self._parameter_required(cand_param)
            if not was and now:
                self._emit(where, "parameter_became_required", True,
                           f"{location} parameter {name} became required")
            elif was and not now:
                self._emit(where, "parameter_became_optional", False,
                           f"{location} parameter {name} became optional")
            self._diff_schema(
                where, _schema_of(base_param), _schema_of(cand_param), _REQUEST, "",
            )

    # -- bodies ------------------------------------------------------------

    def _diff_request_body(self, site: _Site, base: object, cand: object) -> None:
        if base is None and cand is None:
            return
        if base is None:
            body = _mapping(self._resolve("candidate", cand), "candidate requestBody")
            if body.get("required") is True:
                self._emit(site, "request_body_required_added", True, "a required request body was added")
            else:
                self._emit(site, "request_body_added", False, "an optional request body was added")
            return
        if cand is None:
            self._emit(site, "request_body_removed", False, "the request body was removed")
            return
        base_body = _mapping(self._resolve("base", base), "base requestBody")
        cand_body = _mapping(self._resolve("candidate", cand), "candidate requestBody")
        was, now = base_body.get("required") is True, cand_body.get("required") is True
        if not was and now:
            self._emit(site, "request_body_became_required", True, "the request body became required")
        elif was and not now:
            self._emit(site, "request_body_became_optional", False, "the request body became optional")
        self._diff_content(site, base_body.get("content"), cand_body.get("content"), _REQUEST)

    def _diff_responses(self, site: _Site, base: object, cand: object) -> None:
        base_map = {str(k): v for k, v in _mapping(base, "base 'responses'").items()}
        cand_map = {str(k): v for k, v in _mapping(cand, "candidate 'responses'").items()}
        for status in sorted(set(base_map) | set(cand_map)):
            where = _Site(site.path, site.method, status)
            if status not in cand_map:
                self._emit(where, "response_removed", True, f"response {status} was removed")
            elif status not in base_map:
                self._emit(where, "response_added", False, f"response {status} was added")
            else:
                base_resp = _mapping(self._resolve("base", base_map[status]), f"base response {status}")
                cand_resp = _mapping(self._resolve("candidate", cand_map[status]), f"candidate response {status}")
                self._diff_content(where, base_resp.get("content"), cand_resp.get("content"), _RESPONSE)

    def _diff_content(self, site: _Site, base: object, cand: object, direction: str) -> None:
        base_map = _mapping(base, "base 'content'")
        cand_map = _mapping(cand, "candidate 'content'")
        for media in sorted(set(base_map) | set(cand_map)):
            where = _Site(site.path, site.method, site.status, None, media)
            if media not in cand_map:
                self._emit(where, "media_type_removed", True, f"media type {media} was removed")
            elif media not in base_map:
                self._emit(where, "media_type_added", False, f"media type {media} was added")
            else:
                self._diff_schema(
                    where,
                    _schema_of(_mapping(base_map[media], "base media type")),
                    _schema_of(_mapping(cand_map[media], "candidate media type")),
                    direction, "",
                )

    # -- schemas -----------------------------------------------------------

    def _diff_schema(
        self,
        site: _Site,
        base_node: object,
        cand_node: object,
        direction: str,
        field: str,
    ) -> None:
        base = self._resolve("base", base_node)
        cand = self._resolve("candidate", cand_node)
        if not isinstance(base, Mapping) or not isinstance(cand, Mapping):
            return
        pair = (id(base), id(cand))
        if pair in self._active:
            return
        self._active.add(pair)
        try:
            self._compare_schema_objects(site, base, cand, direction, field)
        finally:
            self._active.discard(pair)

    def _compare_schema_objects(
        self, site: _Site, base: Mapping, cand: Mapping, direction: str, field: str
    ) -> None:
        where = f"{field or 'body'}"
        request = direction == _REQUEST

        if base.get("type") != cand.get("type"):
            self._emit(
                site, "type_changed", True,
                f"type of {where} changed from {base.get('type')!r} to {cand.get('type')!r}",
                field,
            )

        base_enum, cand_enum = base.get("enum"), cand.get("enum")
        if base_enum is None and cand_enum is not None:
            self._emit(site, "enum_narrowed", True, f"{where} is now restricted to an enum", field)
        elif base_enum is not None and cand_enum is None:
            self._emit(site, "enum_widened", False, f"{where} is no longer restricted to an enum", field)
        elif base_enum is not None and cand_enum is not None:
            for value in base_enum:
                if value not in cand_enum:
                    self._emit(site, "enum_narrowed", True,
                               f"enum value {value!r} removed from {where}", field)
            for value in cand_enum:
                if value not in base_enum:
                    self._emit(site, "enum_value_added", False,
                               f"enum value {value!r} added to {where}", field)

        base_props = _mapping(base.get("properties"), f"base schema {where} 'properties'")
        cand_props = _mapping(cand.get("properties"), f"candidate schema {where} 'properties'")
        base_required = set(base.get("required") or ())
        cand_required = set(cand.get("required") or ())

        for name in sorted(set(base_props) | set(cand_props)):
            child = f"{field}.{name}" if field else name
            if name not in cand_props:
                if request:
                    self._emit(site, "field_removed", False, f"field {child} was removed", child)
                else:
                    self._emit(site, "response_property_removed", True,
                               f"response property {child} was removed", child)
                continue
            if name not in base_props:
                if not request:
                    self._emit(site, "response_property_added", False,
                               f"response property {child} was added", child)
                elif name in cand_required:
                    self._emit(site, "required_field_added", True,
                               f"required request field {child} was added", child)
                else:
                    self._emit(site, "optional_field_added", False,
                               f"optional request field {child} was added", child)
                continue

            was, now = name in base_required, name in cand_required
            if not was and now:
                if request:
                    self._emit(site, "field_became_required", True,
                               f"request field {child} became required", child)
                else:
                    self._emit(site, "response_property_became_required", False,
                               f"response property {child} became required", child)
            elif was and not now:
                if request:
                    self._emit(site, "field_became_optional", False,
                               f"request field {child} became optional", child)
                else:
                    self._emit(site, "response_property_became_optional", True,
                               f"response property {child} became optional", child)
            self._diff_schema(site, base_props[name], cand_props[name], direction, child)

        base_items, cand_items = base.get("items"), cand.get("items")
        if isinstance(base_items, Mapping) and isinstance(cand_items, Mapping):
            self._diff_schema(site, base_items, cand_items, direction, f"{field}[]")


def _schema_of(parameter_or_media: Mapping) -> object:
    return parameter_or_media.get("schema") or {}


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        change.method or "",
        change.status or "",
        change.location or "",
        change.name or "",
        change.field,
        change.kind,
        change.message,
    )


def compare_openapi(base: object, candidate: object) -> DiffReport:
    """Compare two OpenAPI documents (mappings or JSON text) and classify changes.

    Returns a :class:`DiffReport` whose ``changes`` are sorted by path, method,
    status, parameter location and name, schema field, kind and message, so the
    same pair of documents always produces the same report.
    """
    base_doc = _load(base, "base")
    cand_doc = _load(candidate, "candidate")
    return DiffReport(changes=_Comparator(base_doc, cand_doc).run())
