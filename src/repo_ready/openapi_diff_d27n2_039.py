"""Compare two OpenAPI 3.x documents and classify each difference.

Pure standard library.  :func:`compare_openapi_specs` takes the ``base`` and
``candidate`` documents (mappings, as returned by :func:`json.loads`) and
reports every difference it understands as an :class:`OpenApiChange`.  Each
change is marked ``breaking`` or not; the result's ``has_breaking_changes``
is the gate verdict.

Compared, per path, HTTP method, parameter, request body and response status:

* paths and operations: removed ones are breaking, added ones are not.
* parameters (path-level ones merged into each operation, keyed by ``in``
  and ``name``): newly required parameters and optional ones that became
  required are breaking; optional ones added, removed or made optional are
  not.
* request bodies and their media types: a body or media type that goes away
  is breaking only for media types; a body that becomes required is breaking.
* response status codes and their media types: removed ones are breaking.
* schemas, recursively through ``properties``, ``items`` and
  ``additionalProperties``:
  - request fields: a newly required field (new or existing) is breaking;
    added optional fields, removed fields and fields made optional are not.
  - response properties: removed properties and properties made optional are
    breaking; added properties and properties made required are not.
  - ``type``: changed, or added where none was declared, is breaking.
  - ``enum``: narrowed (a value removed), or added where none was declared,
    is breaking for requests and responses alike; a gained value, or an enum
    removed altogether, is not.

Local ``$ref`` pointers such as ``#/components/schemas/Pet`` are resolved;
other references are rejected.  Recursive schemas are compared once per
pair of nodes on the current stack, so they terminate.  Keywords not listed
above (``allOf``, ``oneOf``, formats, and so on) are not compared.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order), status,
kind, target and message, so the result depends only on the documents'
contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffResult",
    "compare_openapi_specs",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level
    changes.  ``status`` is the response status code, ``None`` otherwise.
    ``target`` names the parameter (``query:limit``) or the schema location
    (``body[application/json].address.city``) the change is about, or is
    ``None`` for operation-level changes.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    status: str | None
    target: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffResult:
    """Sorted change records and the gate verdict for one comparison."""

    changes: tuple[OpenApiChange, ...]
    has_breaking_changes: bool


@dataclass(frozen=True)
class _Site:
    """Where a change happens: a path, optionally narrowed to an operation or status."""

    path: str
    method: str | None = None
    status: str | None = None

    def label(self) -> str:
        if self.method is None:
            return f"path {self.path}"
        route = f"{self.method.upper()} {self.path}"
        if self.status is None:
            return route
        return f"{route} response {self.status}"


def _mapping(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _optional_mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    return _mapping(value, label)


def _list(value: object, label: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array, got {type(value).__name__}")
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


def _parameters(
    document: Mapping, declared: object, label: str
) -> dict[tuple[str, str], tuple[bool, object]]:
    """Map each parameter's ``(in, name)`` to ``(required, schema)``."""
    if declared is None:
        return {}
    result: dict[tuple[str, str], tuple[bool, object]] = {}
    for entry in _list(declared, f"{label}: parameters"):
        parameter = _mapping(_resolve(document, entry, label), f"{label}: parameter")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
        required = location == "path" or parameter.get("required") is True
        result[(location, name)] = (required, parameter.get("schema"))
    return result


def _operation_parameters(
    document: Mapping, item: Mapping, operation: Mapping, label: str
) -> dict[tuple[str, str], tuple[bool, object]]:
    """Path-level parameters overridden by the operation's own parameters."""
    shared = _parameters(document, item.get("parameters"), label)
    own = _parameters(document, operation.get("parameters"), label)
    return {**shared, **own}


def _content(value: object, label: str) -> Mapping:
    return _optional_mapping(value, f"{label}: content")


class _Differ:
    """Walks both documents and collects the changes."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []
        self._active: set[tuple[int, int]] = set()

    def add(
        self, site: _Site, kind: str, breaking: bool, target: str | None, text: str
    ) -> None:
        detail = f"{target}: {text}" if target else text
        self.changes.append(
            OpenApiChange(
                kind, breaking, site.path, site.method, site.status, target,
                f"{site.label()}: {detail}",
            )
        )

    # -- paths and operations -------------------------------------------------

    def compare_paths(self) -> None:
        base_paths = _optional_mapping(self.base.get("paths"), "base: paths")
        cand_paths = _optional_mapping(self.candidate.get("paths"), "candidate: paths")
        for path, item in base_paths.items():
            _mapping(item, f"base: path item {path!r}")
        for path, item in cand_paths.items():
            _mapping(item, f"candidate: path item {path!r}")
        for path in base_paths:
            if path not in cand_paths:
                self.add(_Site(path), "path_removed", True, None, "path was removed")
        for path in cand_paths:
            if path not in base_paths:
                self.add(_Site(path), "path_added", False, None, "path was added")
        for path in base_paths:
            if path in cand_paths:
                self.compare_path_item(path, base_paths[path], cand_paths[path])

    def compare_path_item(self, path: str, base_item: Mapping, cand_item: Mapping) -> None:
        for method in HTTP_METHODS:
            in_base, in_cand = method in base_item, method in cand_item
            site = _Site(path, method)
            if in_base and not in_cand:
                self.add(site, "operation_removed", True, None, "operation was removed")
            elif in_cand and not in_base:
                self.add(site, "operation_added", False, None, "operation was added")
            elif in_base and in_cand:
                self.compare_operation(
                    site,
                    _mapping(base_item[method], f"base {path} {method}"),
                    _mapping(cand_item[method], f"candidate {path} {method}"),
                    base_item,
                    cand_item,
                )

    def compare_operation(
        self,
        site: _Site,
        base_op: Mapping,
        cand_op: Mapping,
        base_item: Mapping,
        cand_item: Mapping,
    ) -> None:
        base_params = _operation_parameters(
            self.base, base_item, base_op, f"base {site.label()}"
        )
        cand_params = _operation_parameters(
            self.candidate, cand_item, cand_op, f"candidate {site.label()}"
        )
        self.compare_parameters(site, base_params, cand_params)
        self.compare_request_body(site, base_op, cand_op)
        self.compare_responses(site, base_op, cand_op)

    # -- parameters and request bodies ----------------------------------------

    def compare_parameters(
        self,
        site: _Site,
        base_params: Mapping,
        cand_params: Mapping,
    ) -> None:
        for key in base_params:
            if key not in cand_params:
                location, name = key
                self.add(
                    site, "parameter_removed", False, f"{location}:{name}",
                    "parameter was removed",
                )
        for key, (required, schema) in cand_params.items():
            location, name = key
            target = f"{location}:{name}"
            if key not in base_params:
                if required:
                    self.add(
                        site, "parameter_required_added", True, target,
                        "required parameter was added",
                    )
                else:
                    self.add(
                        site, "parameter_added", False, target, "optional parameter was added"
                    )
                continue
            base_required, base_schema = base_params[key]
            if required and not base_required:
                self.add(
                    site, "parameter_became_required", True, target,
                    "parameter became required",
                )
            elif base_required and not required:
                self.add(
                    site, "parameter_became_optional", False, target,
                    "parameter became optional",
                )
            self.compare_schema(site, base_schema, schema, target, _REQUEST)

    def compare_request_body(self, site: _Site, base_op: Mapping, cand_op: Mapping) -> None:
        base_body = base_op.get("requestBody")
        cand_body = cand_op.get("requestBody")
        base_body = _resolve(self.base, base_body, f"base {site.label()}")
        cand_body = _resolve(self.candidate, cand_body, f"candidate {site.label()}")
        if base_body is None and cand_body is None:
            return
        if base_body is None:
            cand_body = _mapping(cand_body, f"candidate {site.label()}: requestBody")
            if cand_body.get("required") is True:
                self.add(
                    site, "request_body_required_added", True, None,
                    "required request body was added",
                )
            else:
                self.add(site, "request_body_added", False, None, "request body was added")
            return
        if cand_body is None:
            self.add(site, "request_body_removed", False, None, "request body was removed")
            return
        base_body = _mapping(base_body, f"base {site.label()}: requestBody")
        cand_body = _mapping(cand_body, f"candidate {site.label()}: requestBody")
        base_required = base_body.get("required") is True
        cand_required = cand_body.get("required") is True
        if cand_required and not base_required:
            self.add(
                site, "request_body_became_required", True, None,
                "request body became required",
            )
        elif base_required and not cand_required:
            self.add(
                site, "request_body_became_optional", False, None,
                "request body became optional",
            )
        self.compare_content(
            site,
            _content(base_body.get("content"), f"base {site.label()}"),
            _content(cand_body.get("content"), f"candidate {site.label()}"),
            _REQUEST,
        )

    # -- responses -------------------------------------------------------------

    def compare_responses(self, site: _Site, base_op: Mapping, cand_op: Mapping) -> None:
        base_responses = _optional_mapping(base_op.get("responses"), f"base {site.label()}: responses")
        cand_responses = _optional_mapping(cand_op.get("responses"), f"candidate {site.label()}: responses")
        for status in base_responses:
            if status not in cand_responses:
                self.add(
                    _Site(site.path, site.method, status), "response_removed", True, None,
                    "response status was removed",
                )
        for status in cand_responses:
            if status not in base_responses:
                self.add(
                    _Site(site.path, site.method, status), "response_added", False, None,
                    "response status was added",
                )
        for status in base_responses:
            if status not in cand_responses:
                continue
            status_site = _Site(site.path, site.method, status)
            base_resp = _resolve(self.base, base_responses[status], f"base {status_site.label()}")
            cand_resp = _resolve(
                self.candidate, cand_responses[status], f"candidate {status_site.label()}"
            )
            self.compare_content(
                status_site,
                _content(_mapping(base_resp, status_site.label()).get("content"), status_site.label()),
                _content(_mapping(cand_resp, status_site.label()).get("content"), status_site.label()),
                _RESPONSE,
            )

    # -- media types and schemas ----------------------------------------------

    def compare_content(
        self, site: _Site, base_content: Mapping, cand_content: Mapping, direction: str
    ) -> None:
        for media_type in base_content:
            if media_type not in cand_content:
                self.add(
                    site, f"{direction}_media_type_removed", True,
                    f"body[{media_type}]", "media type was removed",
                )
        for media_type in cand_content:
            if media_type not in base_content:
                self.add(
                    site, f"{direction}_media_type_added", False,
                    f"body[{media_type}]", "media type was added",
                )
        for media_type in base_content:
            if media_type not in cand_content:
                continue
            base_media = _mapping(base_content[media_type], f"base {site.label()}: media type")
            cand_media = _mapping(cand_content[media_type], f"candidate {site.label()}: media type")
            self.compare_schema(
                site,
                base_media.get("schema"),
                cand_media.get("schema"),
                f"body[{media_type}]",
                direction,
            )

    def compare_schema(
        self, site: _Site, base: object, cand: object, target: str, direction: str
    ) -> None:
        """Compare two schema nodes; ``None`` stands for an empty schema."""
        base = _resolve(self.base, {} if base is None else base, site.label())
        cand = _resolve(self.candidate, {} if cand is None else cand, site.label())
        if not isinstance(base, Mapping) or not isinstance(cand, Mapping):
            return
        key = (id(base), id(cand))
        if key in self._active:
            return
        self._active.add(key)
        try:
            self._compare_schema_node(site, base, cand, target, direction)
        finally:
            self._active.discard(key)

    def _compare_schema_node(
        self, site: _Site, base: Mapping, cand: Mapping, target: str, direction: str
    ) -> None:
        base_type, cand_type = base.get("type"), cand.get("type")
        if base_type is None and cand_type is not None:
            self.add(site, "type_added", True, target, f"type {cand_type!r} was added")
        elif base_type is not None and cand_type is None:
            self.add(site, "type_removed", False, target, "type was removed")
        elif base_type != cand_type:
            self.add(
                site, "type_changed", True, target,
                f"type changed from {base_type!r} to {cand_type!r}",
            )
            return

        self._compare_enum(site, base, cand, target)

        base_props = _optional_mapping(base.get("properties"), f"{site.label()}: properties")
        cand_props = _optional_mapping(cand.get("properties"), f"{site.label()}: properties")
        base_required = set(_list(base.get("required") or [], f"{site.label()}: required"))
        cand_required = set(_list(cand.get("required") or [], f"{site.label()}: required"))

        for name in base_props:
            field = _join(target, name)
            if name not in cand_props:
                if direction == _REQUEST:
                    self.add(site, "request_field_removed", False, field, "field was removed")
                else:
                    self.add(
                        site, "response_property_removed", True, field, "property was removed"
                    )
                continue
            if direction == _REQUEST:
                if name in cand_required and name not in base_required:
                    self.add(
                        site, "request_field_became_required", True, field,
                        "field became required",
                    )
                elif name in base_required and name not in cand_required:
                    self.add(
                        site, "request_field_became_optional", False, field,
                        "field became optional",
                    )
            else:
                if name in base_required and name not in cand_required:
                    self.add(
                        site, "response_property_became_optional", True, field,
                        "property became optional",
                    )
                elif name in cand_required and name not in base_required:
                    self.add(
                        site, "response_property_became_required", False, field,
                        "property became required",
                    )
            self.compare_schema(
                site, base_props[name], cand_props[name], field, direction
            )

        for name in cand_props:
            if name in base_props:
                continue
            field = _join(target, name)
            if direction == _REQUEST:
                if name in cand_required:
                    self.add(
                        site, "request_field_required_added", True, field,
                        "required field was added",
                    )
                else:
                    self.add(site, "request_field_added", False, field, "optional field was added")
            else:
                self.add(site, "response_property_added", False, field, "property was added")

        if "items" in base and "items" in cand:
            self.compare_schema(
                site, base["items"], cand["items"], f"{target}[]", direction
            )
        if isinstance(base.get("additionalProperties"), Mapping) and isinstance(
            cand.get("additionalProperties"), Mapping
        ):
            self.compare_schema(
                site,
                base["additionalProperties"],
                cand["additionalProperties"],
                f"{target}{{}}",
                direction,
            )

    def _compare_enum(self, site: _Site, base: Mapping, cand: Mapping, target: str) -> None:
        base_enum, cand_enum = base.get("enum"), cand.get("enum")
        if base_enum is None and cand_enum is None:
            return
        if base_enum is None:
            self.add(site, "enum_added", True, target, "enum was added")
            return
        if cand_enum is None:
            self.add(site, "enum_removed", False, target, "enum was removed")
            return
        base_values = _list(base_enum, f"{site.label()}: enum")
        cand_values = _list(cand_enum, f"{site.label()}: enum")
        removed = [value for value in base_values if value not in cand_values]
        added = [value for value in cand_values if value not in base_values]
        if removed:
            self.add(
                site, "enum_narrowed", True, target,
                f"enum values removed: {', '.join(map(repr, removed))}",
            )
        if added:
            self.add(
                site, "enum_value_added", False, target,
                f"enum values added: {', '.join(map(repr, added))}",
            )


def _join(target: str, name: str) -> str:
    return f"{target}.{name}" if target else name


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method or "", -1),
        change.status or "",
        change.kind,
        change.target or "",
        change.message,
    )


def compare_openapi_specs(base: object, candidate: object) -> OpenApiDiffResult:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document, as a JSON object (mapping).
        candidate: The new document, as a JSON object (mapping).

    Returns:
        An :class:`OpenApiDiffResult` whose ``changes`` are sorted and whose
        ``has_breaking_changes`` is ``True`` when any change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a part of a document is malformed or a ``$ref`` is
            not local or cannot be resolved.
    """
    if not isinstance(base, Mapping):
        raise TypeError(f"base must be a JSON object, got {type(base).__name__}")
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a JSON object, got {type(candidate).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    changes = tuple(sorted(differ.changes, key=_sort_key))
    return OpenApiDiffResult(
        changes=changes,
        has_breaking_changes=any(change.breaking for change in changes),
    )
