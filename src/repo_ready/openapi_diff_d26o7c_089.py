"""Compare two OpenAPI 3.x documents and classify API changes as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
document (already parsed into dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`ApiChange` per difference plus a ``has_breaking_changes``
gate verdict.

The comparison covers this subset of the specification:

* ``paths`` and the HTTP methods under each path item;
* operation ``parameters`` (merged with path-level ones and keyed by
  ``in`` and ``name``), their ``required`` flag and their ``schema``;
* ``requestBody``: presence, ``required`` flag, media types and schemas;
* ``responses``: status codes, media types and schemas.

Schemas are compared on ``type``, ``enum``, ``properties``, ``required``
and ``items``, recursing into kept properties and items.  Local ``$ref``
pointers (``#/...``) are followed, with recursive schemas visited once;
external references are not followed.

A change is *breaking* (kind in :data:`BREAKING_KINDS`) when existing clients
may stop working: removed paths, operations, parameters, request bodies,
media types, response codes or schema fields; newly required parameters,
request bodies or request fields; narrowed enums; and changed types.
Additions of optional elements, relaxed requirements and widened enums are
non-breaking.  ``required`` changes are only tracked in request schemas.

Each change carries the API ``path``, the lower-case ``method`` (empty for
path-level changes) and a ``location``: a JSON Pointer into the document
where parameters are addressed as ``parameters/<in>/<name>``.  Changes are
sorted by path, method, location and kind, so the result depends only on
the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "NON_BREAKING_KINDS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys of a path item, in the order they are compared.
HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")

#: Kinds that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_removed",
        "required_parameter_added",
        "parameter_became_required",
        "request_body_removed",
        "required_request_body_added",
        "request_body_became_required",
        "media_type_removed",
        "response_removed",
        "field_removed",
        "required_field_added",
        "field_became_required",
        "enum_narrowed",
        "type_changed",
    }
)

#: Kinds that existing clients can safely ignore.
NON_BREAKING_KINDS = frozenset(
    {
        "path_added",
        "operation_added",
        "optional_parameter_added",
        "parameter_became_optional",
        "optional_request_body_added",
        "request_body_became_optional",
        "media_type_added",
        "response_added",
        "field_added",
        "field_became_optional",
        "enum_widened",
    }
)

#: Every kind of change :func:`diff_openapi` reports.
CHANGE_KINDS = BREAKING_KINDS | NON_BREAKING_KINDS


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents."""

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted changes found by :func:`diff_openapi`."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _child(location: str, *tokens: str) -> str:
    for token in tokens:
        location += "/" + token.replace("~", "~0").replace("/", "~1")
    return location


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _list(value: object) -> list:
    return value if isinstance(value, list) else []


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers from ``node``; return ``{}`` if unresolvable."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            node = _mapping(node).get(token.replace("~1", "/").replace("~0", "~"))
    return _mapping(node)


def _parameter_required(parameter: Mapping) -> bool:
    return parameter.get("required") is True or parameter.get("in") == "path"


def _check_document(document: object, label: str) -> Mapping:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    version = document.get("openapi")
    if version is not None and not str(version).startswith("3."):
        raise ValueError(f"{label} is not an OpenAPI 3.x document (openapi: {version!r})")
    return document


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, path: str, method: str, location: str, kind: str, message: str) -> None:
        self.changes.append(ApiChange(path, method, location, kind, kind in BREAKING_KINDS, message))

    def compare_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            location = _child("#/paths", path)
            if path not in candidate_paths:
                self.add(path, "", location, "path_removed", f"path {path} was removed")
            elif path not in base_paths:
                self.add(path, "", location, "path_added", f"path {path} was added")
            else:
                self.compare_path_item(
                    path,
                    location,
                    _resolve(self.base, base_paths[path]),
                    _resolve(self.candidate, candidate_paths[path]),
                )

    def compare_path_item(self, path: str, location: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            operation_location = _child(location, method)
            label = f"{method.upper()} {path}"
            if method in base_item and method not in candidate_item:
                self.add(path, method, operation_location, "operation_removed", f"{label} was removed")
            elif method in candidate_item and method not in base_item:
                self.add(path, method, operation_location, "operation_added", f"{label} was added")
            elif method in base_item:
                base_operation = _resolve(self.base, base_item[method])
                candidate_operation = _resolve(self.candidate, candidate_item[method])
                self.compare_parameters(
                    path,
                    method,
                    operation_location,
                    self.parameters(self.base, base_item, base_operation),
                    self.parameters(self.candidate, candidate_item, candidate_operation),
                )
                self.compare_request_body(path, method, operation_location, base_operation, candidate_operation)
                self.compare_responses(path, method, operation_location, base_operation, candidate_operation)

    @staticmethod
    def parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Merge path-level and operation parameters, the latter taking precedence."""
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in (*_list(item.get("parameters")), *_list(operation.get("parameters"))):
            parameter = _resolve(document, raw)
            where, name = parameter.get("in"), parameter.get("name")
            if isinstance(where, str) and isinstance(name, str):
                merged[(where, name)] = parameter
        return merged

    def compare_parameters(
        self,
        path: str,
        method: str,
        location: str,
        base: dict[tuple[str, str], Mapping],
        candidate: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(set(base) | set(candidate)):
            where, name = key
            parameter_location = _child(location, "parameters", where, name)
            label = f"{where} parameter {name!r}"
            if key not in candidate:
                self.add(path, method, parameter_location, "parameter_removed", f"{label} was removed")
            elif key not in base:
                if _parameter_required(candidate[key]):
                    self.add(path, method, parameter_location, "required_parameter_added", f"required {label} was added")
                else:
                    self.add(path, method, parameter_location, "optional_parameter_added", f"optional {label} was added")
            else:
                was_required = _parameter_required(base[key])
                now_required = _parameter_required(candidate[key])
                if now_required and not was_required:
                    self.add(path, method, parameter_location, "parameter_became_required", f"{label} is now required")
                elif was_required and not now_required:
                    self.add(path, method, parameter_location, "parameter_became_optional", f"{label} is no longer required")
                self.compare_schema(
                    path,
                    method,
                    _child(parameter_location, "schema"),
                    base[key].get("schema"),
                    candidate[key].get("schema"),
                    "request",
                )

    def compare_request_body(
        self, path: str, method: str, location: str, base_operation: Mapping, candidate_operation: Mapping
    ) -> None:
        base_raw = base_operation.get("requestBody")
        candidate_raw = candidate_operation.get("requestBody")
        if base_raw is None and candidate_raw is None:
            return
        location = _child(location, "requestBody")
        base_body = _resolve(self.base, base_raw)
        candidate_body = _resolve(self.candidate, candidate_raw)
        was_required = base_body.get("required") is True
        now_required = candidate_body.get("required") is True
        if candidate_raw is None:
            self.add(path, method, location, "request_body_removed", "request body was removed")
        elif base_raw is None:
            if now_required:
                self.add(path, method, location, "required_request_body_added", "required request body was added")
            else:
                self.add(path, method, location, "optional_request_body_added", "optional request body was added")
        else:
            if now_required and not was_required:
                self.add(path, method, location, "request_body_became_required", "request body is now required")
            elif was_required and not now_required:
                self.add(path, method, location, "request_body_became_optional", "request body is no longer required")
            self.compare_content(path, method, location, base_body, candidate_body, "request")

    def compare_responses(
        self, path: str, method: str, location: str, base_operation: Mapping, candidate_operation: Mapping
    ) -> None:
        # Status codes may be parsed as integers from YAML, so normalise to text.
        base = {str(code): raw for code, raw in _mapping(base_operation.get("responses")).items()}
        candidate = {str(code): raw for code, raw in _mapping(candidate_operation.get("responses")).items()}
        for code in sorted(set(base) | set(candidate)):
            response_location = _child(location, "responses", code)
            if code not in candidate:
                self.add(path, method, response_location, "response_removed", f"response {code} was removed")
            elif code not in base:
                self.add(path, method, response_location, "response_added", f"response {code} was added")
            else:
                self.compare_content(
                    path,
                    method,
                    response_location,
                    _resolve(self.base, base[code]),
                    _resolve(self.candidate, candidate[code]),
                    "response",
                )

    def compare_content(
        self, path: str, method: str, location: str, base: Mapping, candidate: Mapping, direction: str
    ) -> None:
        base_content = _mapping(base.get("content"))
        candidate_content = _mapping(candidate.get("content"))
        for media_type in sorted(set(base_content) | set(candidate_content)):
            media_location = _child(location, "content", media_type)
            if media_type not in candidate_content:
                self.add(path, method, media_location, "media_type_removed", f"{direction} media type {media_type} was removed")
            elif media_type not in base_content:
                self.add(path, method, media_location, "media_type_added", f"{direction} media type {media_type} was added")
            else:
                self.compare_schema(
                    path,
                    method,
                    _child(media_location, "schema"),
                    _mapping(base_content[media_type]).get("schema"),
                    _mapping(candidate_content[media_type]).get("schema"),
                    direction,
                )

    def compare_schema(
        self,
        path: str,
        method: str,
        location: str,
        base_raw: object,
        candidate_raw: object,
        direction: str,
        seen: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        if base_raw is None or candidate_raw is None:
            return
        base = _resolve(self.base, base_raw)
        candidate = _resolve(self.candidate, candidate_raw)
        # Recursive $ref schemas resolve to the same objects; stop when a pair repeats.
        pair = (id(base), id(candidate))
        if pair in seen:
            return
        seen = seen | {pair}

        if base.get("type") != candidate.get("type"):
            self.add(
                path, method, location, "type_changed",
                f"{direction} schema type changed from {base.get('type')!r} to {candidate.get('type')!r}",
            )
        self.compare_enum(path, method, location, base.get("enum"), candidate.get("enum"), direction)

        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(_list(base.get("required")))
        candidate_required = set(_list(candidate.get("required")))
        for name in sorted(set(base_properties) | set(candidate_properties)):
            field_location = _child(location, "properties", name)
            label = f"{direction} field {name!r}"
            if name not in candidate_properties:
                self.add(path, method, field_location, "field_removed", f"{label} was removed")
            elif name not in base_properties:
                if direction == "request" and name in candidate_required:
                    self.add(path, method, field_location, "required_field_added", f"required {label} was added")
                else:
                    self.add(path, method, field_location, "field_added", f"{label} was added")
            else:
                if direction == "request":
                    if name in candidate_required and name not in base_required:
                        self.add(path, method, field_location, "field_became_required", f"{label} is now required")
                    elif name in base_required and name not in candidate_required:
                        self.add(path, method, field_location, "field_became_optional", f"{label} is no longer required")
                self.compare_schema(
                    path, method, field_location, base_properties[name], candidate_properties[name], direction, seen
                )

        self.compare_schema(
            path, method, _child(location, "items"), base.get("items"), candidate.get("items"), direction, seen
        )

    def compare_enum(
        self, path: str, method: str, location: str, base: object, candidate: object, direction: str
    ) -> None:
        if isinstance(base, list) and isinstance(candidate, list):
            removed = [value for value in base if value not in candidate]
            added = [value for value in candidate if value not in base]
            if removed:
                self.add(path, method, location, "enum_narrowed", f"{direction} enum no longer allows {removed!r}")
            if added:
                self.add(path, method, location, "enum_widened", f"{direction} enum now allows {added!r}")
        elif isinstance(candidate, list):
            self.add(path, method, location, "enum_narrowed", f"{direction} values are now restricted to {candidate!r}")
        elif isinstance(base, list):
            self.add(path, method, location, "enum_widened", f"{direction} values are no longer restricted to an enum")


def _sort_key(change: ApiChange) -> tuple[str, str, str, str]:
    return (change.path, change.method, change.location, change.kind)


def diff_openapi(base: object, candidate: object) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` OpenAPI document.

    Args:
        base: The published OpenAPI 3.x document, as a parsed mapping.
        candidate: The proposed document, in the same form.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a document declares an ``openapi`` version other than 3.x.
    """
    differ = _Differ(_check_document(base, "base"), _check_document(candidate, "candidate"))
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
