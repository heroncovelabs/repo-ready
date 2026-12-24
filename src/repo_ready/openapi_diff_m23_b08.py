"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the ``base``
and ``candidate`` documents and returns an :class:`OpenApiDiff` holding one
:class:`ChangeRecord` per difference plus a ``has_breaking_changes`` verdict
suitable for a CI gate.  The compared subset is:

* ``paths``: a removed path is breaking, an added path is not.
* HTTP methods of a kept path: a removed operation is breaking, an added one
  is not.
* Parameters of a kept operation (path-level ones overridden by the
  operation's own, keyed by ``in`` and ``name``): a new required parameter or
  an optional one that became required is breaking; a new optional parameter
  or a removed parameter is not.  Path parameters are always required.
* Request body schemas, per media type: a new required property or an existing
  property that became required is breaking; a new optional property or a
  removed property is not.  A removed media type is breaking.
* Response status codes: a removed status code is breaking, an added one is
  not.  In response schemas a removed property is breaking and an added
  property is not.  A removed media type is breaking.
* In every compared schema, an ``enum`` that lost values (or was introduced)
  is breaking and one that only gained values is not.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved;
a recursive schema is compared once per pair of references.

Records are sorted by path, method, pointer, then kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiff",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, empty for path-level changes.
    ``pointer`` locates the change inside the operation, for example
    ``parameters.query.limit``, ``request.application/json.address.city`` or
    ``responses.200.application/json.items[].id``; it is empty for path and
    operation changes.
    """

    path: str
    method: str
    pointer: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes from a base document to a candidate, sorted."""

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


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _resolve(document: Mapping, node: object) -> tuple[Mapping, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref."""
    ref = None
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
    return _mapping(node), ref


def _parameters(
    document: Mapping, item: Mapping, operation: Mapping
) -> dict[tuple[str, str], bool]:
    """Map each effective parameter's ``(in, name)`` to whether it is required."""
    result: dict[tuple[str, str], bool] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in declared or ():
            parameter, _ = _resolve(document, entry)
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
            result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _content(document: Mapping, node: object) -> Mapping:
    """Return the ``content`` map (media type to media object) of ``node``."""
    resolved, _ = _resolve(document, node)
    return _mapping(resolved.get("content"))


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(
        self, path: str, method: str, pointer: str, kind: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(ChangeRecord(path, method, pointer, kind, breaking, message))

    def diff_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.add(path, "", "", "path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.add(path, "", "", "path_added", False, f"path {path} was added")
            else:
                self.diff_path_item(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def diff_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_operation, new_operation = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_operation is None and new_operation is None:
                continue
            if new_operation is None:
                self.add(path, method, "", "operation_removed", True, f"{route} was removed")
            elif old_operation is None:
                self.add(path, method, "", "operation_added", False, f"{route} was added")
            else:
                old_operation, new_operation = _mapping(old_operation), _mapping(new_operation)
                self.diff_parameters(
                    path,
                    method,
                    _parameters(self.base, old_item, old_operation),
                    _parameters(self.candidate, new_item, new_operation),
                )
                self.diff_content(
                    path,
                    method,
                    "request",
                    _content(self.base, old_operation.get("requestBody")),
                    _content(self.candidate, new_operation.get("requestBody")),
                    _REQUEST,
                )
                self.diff_responses(
                    path,
                    method,
                    _mapping(old_operation.get("responses")),
                    _mapping(new_operation.get("responses")),
                )

    def diff_parameters(
        self,
        path: str,
        method: str,
        old_parameters: dict[tuple[str, str], bool],
        new_parameters: dict[tuple[str, str], bool],
    ) -> None:
        route = f"{method.upper()} {path}"
        for key in sorted(old_parameters.keys() | new_parameters.keys()):
            location, name = key
            pointer = f"parameters.{location}.{name}"
            label = f"{location} parameter {name!r}"
            if key not in new_parameters:
                self.add(
                    path, method, pointer, "parameter_removed", False,
                    f"{route} no longer accepts {label}",
                )
            elif key not in old_parameters:
                if new_parameters[key]:
                    self.add(
                        path, method, pointer, "required_parameter_added", True,
                        f"{route} now requires new {label}",
                    )
                else:
                    self.add(
                        path, method, pointer, "optional_parameter_added", False,
                        f"{route} accepts new optional {label}",
                    )
            elif new_parameters[key] and not old_parameters[key]:
                self.add(
                    path, method, pointer, "parameter_became_required", True,
                    f"{route} now requires {label}",
                )

    def diff_responses(
        self, path: str, method: str, old_responses: Mapping, new_responses: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        old_codes = {str(code): response for code, response in old_responses.items()}
        new_codes = {str(code): response for code, response in new_responses.items()}
        for code in sorted(old_codes.keys() | new_codes.keys()):
            pointer = f"responses.{code}"
            if code not in new_codes:
                self.add(
                    path, method, pointer, "response_status_removed", True,
                    f"{route} no longer returns status {code}",
                )
            elif code not in old_codes:
                self.add(
                    path, method, pointer, "response_status_added", False,
                    f"{route} may now return status {code}",
                )
            else:
                self.diff_content(
                    path,
                    method,
                    pointer,
                    _content(self.base, old_codes[code]),
                    _content(self.candidate, new_codes[code]),
                    _RESPONSE,
                )

    def diff_content(
        self,
        path: str,
        method: str,
        pointer: str,
        old_content: Mapping,
        new_content: Mapping,
        direction: str,
    ) -> None:
        route = f"{method.upper()} {path}"
        for media_type in sorted(old_content.keys() | new_content.keys()):
            child = f"{pointer}.{media_type}"
            if media_type not in new_content:
                self.add(
                    path, method, child, f"{direction}_media_type_removed", True,
                    f"{route} {direction} no longer supports {media_type}",
                )
            elif media_type not in old_content:
                self.add(
                    path, method, child, f"{direction}_media_type_added", False,
                    f"{route} {direction} now supports {media_type}",
                )
            else:
                self.diff_schema(
                    path,
                    method,
                    child,
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    direction,
                    frozenset(),
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        pointer: str,
        old_node: object,
        new_node: object,
        direction: str,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old_schema, old_ref = _resolve(self.base, old_node)
        new_schema, new_ref = _resolve(self.candidate, new_node)
        if old_ref is not None or new_ref is not None:
            if (old_ref, new_ref) in seen:
                return
            seen = seen | {(old_ref, new_ref)}
        route = f"{method.upper()} {path}"

        old_enum, new_enum = old_schema.get("enum"), new_schema.get("enum")
        if isinstance(new_enum, list):
            if not isinstance(old_enum, list):
                self.add(
                    path, method, pointer, "enum_added", True,
                    f"{route} {pointer} is now restricted to {new_enum!r}",
                )
            else:
                removed = [value for value in old_enum if value not in new_enum]
                added = [value for value in new_enum if value not in old_enum]
                if removed:
                    self.add(
                        path, method, pointer, "enum_narrowed", True,
                        f"{route} {pointer} no longer allows {removed!r}",
                    )
                if added:
                    self.add(
                        path, method, pointer, "enum_widened", False,
                        f"{route} {pointer} now also allows {added!r}",
                    )

        old_properties = _mapping(old_schema.get("properties"))
        new_properties = _mapping(new_schema.get("properties"))
        old_required = set(old_schema.get("required") or ())
        new_required = set(new_schema.get("required") or ())
        for name in sorted(old_properties.keys() | new_properties.keys()):
            child = f"{pointer}.{name}"
            if name not in new_properties:
                self.add(
                    path, method, child, f"{direction}_property_removed",
                    direction == _RESPONSE,
                    f"{route} {direction} property {child} was removed",
                )
            elif name not in old_properties:
                if direction == _REQUEST and name in new_required:
                    self.add(
                        path, method, child, "required_request_property_added", True,
                        f"{route} request now requires new property {child}",
                    )
                else:
                    self.add(
                        path, method, child, f"optional_{direction}_property_added", False,
                        f"{route} {direction} has new optional property {child}",
                    )
            else:
                if direction == _REQUEST and name in new_required and name not in old_required:
                    self.add(
                        path, method, child, "request_property_became_required", True,
                        f"{route} request now requires property {child}",
                    )
                self.diff_schema(
                    path, method, child, old_properties[name], new_properties[name],
                    direction, seen,
                )

        if "items" in old_schema and "items" in new_schema:
            self.diff_schema(
                path, method, f"{pointer}[]", old_schema["items"], new_schema["items"],
                direction, seen,
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        The sorted change records and whether any of them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a parameter lacks ``name``/``in`` or a ``$ref`` is
            not local, circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff_paths()
    changes = tuple(sorted(differ.changes))
    return OpenApiDiff(changes, any(change.breaking for change in changes))
