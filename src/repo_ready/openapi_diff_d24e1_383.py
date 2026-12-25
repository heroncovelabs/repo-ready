"""Compare two OpenAPI 3.x documents and classify every change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a subset of OpenAPI 3.x
in a ``base`` and a ``candidate`` document (both plain dicts, as returned by
:func:`json.loads`) and returns an :class:`OpenApiDiff`:

* **paths** and **HTTP methods**: removing one is breaking, adding one is not.
* **parameters** (path-level merged with operation-level, keyed by ``in`` and
  ``name``): a new required parameter, or an optional one becoming required,
  is breaking; new optional or removed parameters are not.  Path parameters
  are always required.
* **request bodies**: a body becoming required or a removed media type is
  breaking.  In request schemas, a newly required field, a changed type or a
  narrowed ``enum`` is breaking; new optional fields, removed fields and
  widened enums are not.
* **responses**: a removed status code or media type is breaking.  In
  response schemas, a removed property, a property that is no longer
  required, a changed type or a widened ``enum`` is breaking; new properties
  and narrowed enums are not.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers (``#/components/...``) are resolved, and recursive
schemas are visited once.  Composition keywords (``allOf``, ``oneOf``,
``anyOf``) are not interpreted.

Change records are sorted by path, method in :data:`HTTP_METHODS` order,
location and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ChangeRecord",
    "OpenApiDiff",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the parameter, body, response or schema
    field that changed (for example ``requestBody[application/json].name``),
    or ``""`` for path and operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes between two documents, in deterministic order."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _ref(node: object) -> str | None:
    return node.get("$ref") if isinstance(node, Mapping) else None


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _format_values(values: list) -> str:
    return ", ".join(sorted(repr(value) for value in values))


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, -1),
        change.location,
        change.kind,
        change.message,
    )


class _Comparator:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(
        self, severity: str, kind: str, path: str, method: str, location: str, message: str
    ) -> None:
        self.changes.append(ChangeRecord(path, method, location, kind, severity, message))

    def paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.add(BREAKING, "path_removed", path, "", "", f"path {path} was removed")
            elif path not in old_paths:
                self.add(NON_BREAKING, "path_added", path, "", "", f"path {path} was added")
            else:
                self.operations(
                    path,
                    _mapping(_resolve(self.base, old_paths[path])),
                    _mapping(_resolve(self.candidate, new_paths[path])),
                )

    def operations(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old, new = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old is None and new is None:
                continue
            if new is None:
                self.add(BREAKING, "operation_removed", path, method, "", f"{route} was removed")
            elif old is None:
                self.add(NON_BREAKING, "operation_added", path, method, "", f"{route} was added")
            else:
                old, new = _mapping(old), _mapping(new)
                self.parameters(
                    path,
                    method,
                    self.parameter_map(self.base, old_item, old),
                    self.parameter_map(self.candidate, new_item, new),
                )
                self.request_body(path, method, old.get("requestBody"), new.get("requestBody"))
                self.responses(path, method, old.get("responses"), new.get("responses"))

    @staticmethod
    def parameter_map(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to each effective parameter of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else []:
                parameter = _mapping(_resolve(document, entry))
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], Mapping],
        new: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            where = f"parameters[{key[0]}.{key[1]}]"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in new:
                self.add(NON_BREAKING, "parameter_removed", path, method, where,
                         f"{label} was removed")
            elif key not in old:
                if _is_required(new[key]):
                    self.add(BREAKING, "required_parameter_added", path, method, where,
                             f"required {label} was added")
                else:
                    self.add(NON_BREAKING, "optional_parameter_added", path, method, where,
                             f"optional {label} was added")
            else:
                if _is_required(new[key]) and not _is_required(old[key]):
                    self.add(BREAKING, "parameter_became_required", path, method, where,
                             f"{label} became required")
                elif _is_required(old[key]) and not _is_required(new[key]):
                    self.add(NON_BREAKING, "parameter_became_optional", path, method, where,
                             f"{label} became optional")
                self.schema(path, method, where, old[key].get("schema"),
                            new[key].get("schema"), request=True)

    def request_body(self, path: str, method: str, old: object, new: object) -> None:
        old = _mapping(_resolve(self.base, old))
        new = _mapping(_resolve(self.candidate, new))
        if new.get("required") is True and old.get("required") is not True:
            self.add(BREAKING, "request_body_became_required", path, method, "requestBody",
                     "request body became required")
        self.content(path, method, "requestBody", old.get("content"), new.get("content"),
                     request=True)

    def responses(self, path: str, method: str, old: object, new: object) -> None:
        old_codes = {str(code): response for code, response in _mapping(old).items()}
        new_codes = {str(code): response for code, response in _mapping(new).items()}
        for code in sorted(old_codes.keys() | new_codes.keys()):
            where = f"responses[{code}]"
            if code not in new_codes:
                self.add(BREAKING, "response_status_removed", path, method, where,
                         f"response status {code} was removed")
            elif code not in old_codes:
                self.add(NON_BREAKING, "response_status_added", path, method, where,
                         f"response status {code} was added")
            else:
                self.content(
                    path,
                    method,
                    where,
                    _mapping(_resolve(self.base, old_codes[code])).get("content"),
                    _mapping(_resolve(self.candidate, new_codes[code])).get("content"),
                    request=False,
                )

    def content(
        self, path: str, method: str, prefix: str, old: object, new: object, *, request: bool
    ) -> None:
        old, new = _mapping(old), _mapping(new)
        side = "request" if request else "response"
        for media in sorted(old.keys() | new.keys()):
            where = f"{prefix}[{media}]"
            if media not in new:
                self.add(BREAKING, f"{side}_media_type_removed", path, method, where,
                         f"{side} media type {media} was removed")
            elif media not in old:
                self.add(NON_BREAKING, f"{side}_media_type_added", path, method, where,
                         f"{side} media type {media} was added")
            else:
                self.schema(path, method, where, _mapping(old[media]).get("schema"),
                            _mapping(new[media]).get("schema"), request=request)

    def schema(
        self,
        path: str,
        method: str,
        where: str,
        old: object,
        new: object,
        *,
        request: bool,
        seen: frozenset[tuple[str | None, str | None]] = frozenset(),
    ) -> None:
        refs = (_ref(old), _ref(new))
        if refs in seen:
            return
        if None not in refs:
            seen = seen | {refs}
        old = _resolve(self.base, old)
        new = _resolve(self.candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return

        if old.get("type") != new.get("type"):
            self.add(BREAKING, "type_changed", path, method, where,
                     f"{where} type changed from {old.get('type')!r} to {new.get('type')!r}")
            return
        self.enum(path, method, where, old.get("enum"), new.get("enum"), request=request)

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{where}.{name}"
            if name not in new_props:
                if request:
                    self.add(NON_BREAKING, "request_field_removed", path, method, field,
                             f"request field {field} was removed")
                else:
                    self.add(BREAKING, "response_property_removed", path, method, field,
                             f"response property {field} was removed")
            elif name not in old_props:
                if not request:
                    self.add(NON_BREAKING, "response_property_added", path, method, field,
                             f"response property {field} was added")
                elif name in new_required:
                    self.add(BREAKING, "required_request_field_added", path, method, field,
                             f"required request field {field} was added")
                else:
                    self.add(NON_BREAKING, "optional_request_field_added", path, method, field,
                             f"optional request field {field} was added")
            else:
                if request and name in new_required - old_required:
                    self.add(BREAKING, "request_field_became_required", path, method, field,
                             f"request field {field} became required")
                elif not request and name in old_required - new_required:
                    self.add(BREAKING, "response_property_became_optional", path, method, field,
                             f"response property {field} is no longer required")
                self.schema(path, method, field, old_props[name], new_props[name],
                            request=request, seen=seen)

        if "items" in old or "items" in new:
            self.schema(path, method, f"{where}[]", old.get("items"), new.get("items"),
                        request=request, seen=seen)

    def enum(
        self, path: str, method: str, where: str, old: object, new: object, *, request: bool
    ) -> None:
        old_values = old if isinstance(old, list) else None
        new_values = new if isinstance(new, list) else None
        if old_values is None and new_values is None:
            return
        if new_values is None:
            narrowed, widened = [], ["(any value)"]
        elif old_values is None:
            narrowed, widened = ["(any other value)"], []
        else:
            narrowed = [value for value in old_values if value not in new_values]
            widened = [value for value in new_values if value not in old_values]
        if narrowed:
            self.add(BREAKING if request else NON_BREAKING, "enum_narrowed", path, method, where,
                     f"{where} enum no longer allows {_format_values(narrowed)}")
        if widened:
            self.add(NON_BREAKING if request else BREAKING, "enum_widened", path, method, where,
                     f"{where} enum now also allows {_format_values(widened)}")


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI 3.x document ``base`` with ``candidate``.

    Args:
        base: The current (published) document.
        candidate: The proposed document.

    Returns:
        Every detected change, sorted, with ``has_breaking_changes`` set when
        any of them would break existing clients.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparator = _Comparator(base, candidate)
    comparator.paths()
    return OpenApiDiff(tuple(sorted(comparator.changes, key=_sort_key)))
