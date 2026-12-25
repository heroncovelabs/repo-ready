"""Compare two OpenAPI 3.x documents and classify their differences.

Pure standard library.  :func:`diff_openapi` walks a supported subset of a
base and a candidate document and returns an :class:`OpenApiDiff` holding
one :class:`ApiChange` per difference plus a ``has_breaking_changes`` gate
verdict.  The subset compared is:

* ``paths`` and their HTTP methods;
* operation parameters (path-level merged with operation-level, keyed by
  ``in`` and ``name``), including their schema;
* the ``requestBody`` schema of each media type present in both documents;
* response status codes and the schema of each media type present in both.

Schemas are compared recursively through ``properties`` and ``items``, so a
change deep inside a nested object is reported with a dotted ``location``
such as ``request.application/json.address.zip``.  Local ``$ref`` pointers
are resolved; recursive schemas are walked once per reference.

Severity follows the direction data flows.  For requests (parameters and
bodies) a new required field, an optional field becoming required, a
narrowed enum and a changed type are breaking, while new optional fields
and widened enums are not.  For responses a removed property, a widened
enum and a changed type are breaking, while added properties and narrowed
enums are not.  Removed paths, methods and response status codes are
breaking; added ones are not.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order),
location and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names what changed inside the operation, for
    example ``parameter.query.limit`` or ``response.200.application/json.id``;
    it is ``""`` for path and method changes.
    """

    severity: str
    kind: str
    path: str
    method: str
    location: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes and the gate verdict derived from them."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def non_breaking(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if not change.is_breaking)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, severity: str, kind: str, location: str, message: str) -> None:
        self.changes.append(ApiChange(severity, kind, self.path, self.method, location, message))

    # -- documents --------------------------------------------------------

    def run(self) -> list[ApiChange]:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            self.path, self.method = path, ""
            if path not in new_paths:
                self.add(BREAKING, "endpoint_removed", "", f"path {path} was removed")
            elif path not in old_paths:
                self.add(NON_BREAKING, "endpoint_added", "", f"path {path} was added")
            else:
                self._path_item(_mapping(old_paths[path]), _mapping(new_paths[path]))
        return sorted(self.changes, key=_sort_key)

    def _path_item(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            self.method = method
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {self.path}"
            if old_op is None and new_op is None:
                continue
            if new_op is None:
                self.add(BREAKING, "method_removed", "", f"operation {route} was removed")
            elif old_op is None:
                self.add(NON_BREAKING, "method_added", "", f"operation {route} was added")
            else:
                old_op, new_op = _mapping(old_op), _mapping(new_op)
                self._parameters(
                    self._collect_parameters(self.base, old_item, old_op),
                    self._collect_parameters(self.candidate, new_item, new_op),
                )
                self._request_body(old_op.get("requestBody"), new_op.get("requestBody"))
                self._responses(_mapping(old_op.get("responses")), _mapping(new_op.get("responses")))

    # -- parameters -------------------------------------------------------

    @staticmethod
    def _collect_parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter, _ = _resolve(document, entry)
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def _parameters(
        self, old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping]
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            location = f"parameter.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in new:
                self.add(NON_BREAKING, "parameter_removed", location, f"{label} was removed")
                continue
            new_required = _parameter_required(new[key])
            if key not in old:
                if new_required:
                    self.add(BREAKING, "required_parameter_added", location,
                             f"required {label} was added")
                else:
                    self.add(NON_BREAKING, "optional_parameter_added", location,
                             f"optional {label} was added")
                continue
            if new_required and not _parameter_required(old[key]):
                self.add(BREAKING, "parameter_became_required", location,
                         f"{label} became required")
            self._schema(old[key].get("schema"), new[key].get("schema"), location,
                         request=True, seen=frozenset())

    # -- request and response bodies ----------------------------------------

    def _request_body(self, old_body: object, new_body: object) -> None:
        if old_body is None and new_body is None:
            return
        old_body = _resolve(self.base, old_body or {})[0]
        new_body = _resolve(self.candidate, new_body or {})[0]
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(BREAKING, "request_body_became_required", "request",
                     "request body became required")
        self._content(_mapping(old_body.get("content")), _mapping(new_body.get("content")),
                      "request", request=True)

    def _responses(self, old: Mapping, new: Mapping) -> None:
        # Status codes may be written as integers when a document came from YAML.
        old = {str(status): response for status, response in old.items()}
        new = {str(status): response for status, response in new.items()}
        for status in sorted(old.keys() | new.keys()):
            location = f"response.{status}"
            old_response, new_response = old.get(status), new.get(status)
            if new_response is None:
                self.add(BREAKING, "response_status_removed", location,
                         f"response status {status} was removed")
            elif old_response is None:
                self.add(NON_BREAKING, "response_status_added", location,
                         f"response status {status} was added")
            else:
                old_response = _resolve(self.base, old_response)[0]
                new_response = _resolve(self.candidate, new_response)[0]
                self._content(_mapping(old_response.get("content")),
                              _mapping(new_response.get("content")), location, request=False)

    def _content(self, old: Mapping, new: Mapping, prefix: str, *, request: bool) -> None:
        for media_type in sorted(old.keys() & new.keys()):
            self._schema(
                _mapping(old[media_type]).get("schema"),
                _mapping(new[media_type]).get("schema"),
                f"{prefix}.{media_type}",
                request=request,
                seen=frozenset(),
            )

    # -- schemas ------------------------------------------------------------

    def _schema(
        self, old: object, new: object, location: str, *, request: bool, seen: frozenset
    ) -> None:
        if old is None or new is None:
            return
        old, old_ref = _resolve(self.base, old)
        new, new_ref = _resolve(self.candidate, new)
        if old_ref and new_ref:
            if (old_ref, new_ref) in seen:
                return
            seen = seen | {(old_ref, new_ref)}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(BREAKING, "type_changed", location,
                     f"{location} type changed from {old_type!r} to {new_type!r}")
            return

        self._enum(old.get("enum"), new.get("enum"), location, request=request)
        self._properties(old, new, location, request=request, seen=seen)
        self._schema(old.get("items"), new.get("items"), f"{location}[]",
                     request=request, seen=seen)

    def _enum(self, old: object, new: object, location: str, *, request: bool) -> None:
        if not isinstance(old, list) or not isinstance(new, list):
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            severity = BREAKING if request else NON_BREAKING
            self.add(severity, "enum_narrowed", location,
                     f"{location} enum no longer allows {_format_values(removed)}")
        if added:
            severity = NON_BREAKING if request else BREAKING
            self.add(severity, "enum_widened", location,
                     f"{location} enum now allows {_format_values(added)}")

    def _properties(
        self, old: Mapping, new: Mapping, location: str, *, request: bool, seen: frozenset
    ) -> None:
        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        side = "request" if request else "response"
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{location}.{name}"
            if name not in new_props:
                severity = NON_BREAKING if request else BREAKING
                self.add(severity, f"{side}_property_removed", field, f"{field} was removed")
            elif name not in old_props:
                if request and name in new_required:
                    self.add(BREAKING, "request_property_added_required", field,
                             f"required {field} was added")
                else:
                    self.add(NON_BREAKING, f"{side}_property_added", field, f"{field} was added")
            else:
                if request and name in new_required and name not in old_required:
                    self.add(BREAKING, "request_property_became_required", field,
                             f"{field} became required")
                self._schema(old_props[name], new_props[name], field,
                             request=request, seen=seen)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _parameter_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _format_values(values: list) -> str:
    return ", ".join(repr(value) for value in values)


def _resolve(document: Mapping, node: object) -> tuple[Mapping, str]:
    """Follow local ``$ref`` pointers; return the target and the last ref."""
    ref = ""
    visited: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in visited:
            raise ValueError(f"circular $ref {ref!r}")
        visited.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return _mapping(node), ref


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, -1),
        change.location,
        change.kind,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The currently published document, as a parsed mapping.
        candidate: The proposed document, as a parsed mapping.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is ``True``
        when any change is breaking.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return OpenApiDiff(tuple(_Differ(base, candidate).run()))
