"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a base and a candidate
document over the subset of OpenAPI that most often breaks clients:

* paths and their HTTP methods;
* operation parameters, path-level overridden by operation-level, matched by
  location (``in``) and ``name``;
* request body schemas, per media type, recursing through ``properties`` and
  ``items``;
* response status codes and their schemas, per media type, likewise.

Changes are classified from the client's point of view:

``breaking``
    A removed path, method or response status code; a parameter or request
    field that is newly required (added as required, or made required); a
    narrowed enum (values removed, or an enum added where there was none); a
    removed response property.
``non-breaking``
    An added path, method or response status code; an added optional
    parameter or request field; a removed parameter or request field; a
    widened enum; an added response property.

Local ``$ref`` pointers (``#/components/schemas/User``) are resolved, and
recursive schemas are compared once per pair of nodes.  Changes are sorted by
path, method, location and kind, so the result depends only on the documents'
contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "Change", "DiffReport", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class Change:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the changed element within the operation,
    for example ``parameters.query.limit``, ``responses.404`` or
    ``requestBody.application/json.address.city``; it is ``""`` for path and
    method changes.  Array items appear as ``[]`` in the location.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(value: object, label: str) -> Mapping:
    """Return ``value`` as a mapping with string keys; ``None`` is empty."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return {str(key): item for key, item in value.items()}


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


def _parameters(
    document: Mapping, item: Mapping, operation: Mapping
) -> dict[tuple[str, str], Mapping]:
    """Map each effective parameter's ``(location, name)`` to its definition."""
    declared = [*(item.get("parameters") or ()), *(operation.get("parameters") or ())]
    result: dict[tuple[str, str], Mapping] = {}
    for entry in declared:
        parameter = _resolve(document, entry)
        if not isinstance(parameter, Mapping):
            raise ValueError(f"parameter must be an object, got {parameter!r}")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
        result[(location, name)] = parameter
    return result


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


class _Comparison:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(
        self, path: str, method: str, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(Change(path, method, location, kind, breaking, message))

    def run(self) -> DiffReport:
        old_paths = _mapping(self.base.get("paths"), "base paths")
        new_paths = _mapping(self.candidate.get("paths"), "candidate paths")
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.add(path, "", "", "path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.add(path, "", "", "path_added", False, f"path {path} was added")
            else:
                self._compare_path(
                    path,
                    _mapping(old_paths[path], f"base path {path}"),
                    _mapping(new_paths[path], f"candidate path {path}"),
                )
        return DiffReport(tuple(sorted(self.changes)))

    def _compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            if method not in old_item and method not in new_item:
                continue
            route = f"{method.upper()} {path}"
            if method not in new_item:
                self.add(path, method, "", "method_removed", True, f"{route} was removed")
                continue
            if method not in old_item:
                self.add(path, method, "", "method_added", False, f"{route} was added")
                continue
            old_op = _mapping(old_item[method], f"base {route}")
            new_op = _mapping(new_item[method], f"candidate {route}")
            self._compare_parameters(
                path,
                method,
                _parameters(self.base, old_item, old_op),
                _parameters(self.candidate, new_item, new_op),
            )
            self._compare_content(
                path, method, "requestBody",
                old_op.get("requestBody"), new_op.get("requestBody"), request=True,
            )
            self._compare_responses(
                path,
                method,
                _mapping(old_op.get("responses"), f"base {route} responses"),
                _mapping(new_op.get("responses"), f"candidate {route} responses"),
            )

    def _compare_parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], Mapping],
        new: dict[tuple[str, str], Mapping],
    ) -> None:
        route = f"{method.upper()} {path}"
        for key in sorted(old.keys() | new.keys()):
            location, name = key
            where = f"parameters.{location}.{name}"
            if key not in old:
                required = _is_required(new[key])
                label = "required" if required else "optional"
                self.add(
                    path, method, where, "parameter_added", required,
                    f"{route} added {label} {location} parameter {name!r}",
                )
            elif key not in new:
                self.add(
                    path, method, where, "parameter_removed", False,
                    f"{route} removed {location} parameter {name!r}",
                )
            else:
                if _is_required(new[key]) and not _is_required(old[key]):
                    self.add(
                        path, method, where, "parameter_became_required", True,
                        f"{route} now requires {location} parameter {name!r}",
                    )
                self._compare_schema(
                    path, method, where, old[key].get("schema"), new[key].get("schema"),
                    request=True,
                )

    def _compare_responses(
        self, path: str, method: str, old: Mapping, new: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        for status in sorted(old.keys() | new.keys()):
            where = f"responses.{status}"
            if status not in new:
                self.add(
                    path, method, where, "response_removed", True,
                    f"{route} no longer returns status {status}",
                )
            elif status not in old:
                self.add(
                    path, method, where, "response_added", False,
                    f"{route} now returns status {status}",
                )
            else:
                self._compare_content(path, method, where, old[status], new[status], request=False)

    def _compare_content(
        self, path: str, method: str, where: str, old: object, new: object, request: bool
    ) -> None:
        old_body = _mapping(_resolve(self.base, old), f"base {where}")
        new_body = _mapping(_resolve(self.candidate, new), f"candidate {where}")
        old_content = _mapping(old_body.get("content"), f"base {where} content")
        new_content = _mapping(new_body.get("content"), f"candidate {where} content")
        for media in sorted(old_content.keys() & new_content.keys()):
            self._compare_schema(
                path,
                method,
                f"{where}.{media}",
                _mapping(old_content[media], f"base {where}.{media}").get("schema"),
                _mapping(new_content[media], f"candidate {where}.{media}").get("schema"),
                request,
            )

    def _compare_schema(
        self,
        path: str,
        method: str,
        where: str,
        old: object,
        new: object,
        request: bool,
        seen: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        old = _resolve(self.base, old)
        new = _resolve(self.candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        pair = (id(old), id(new))
        if pair in seen:
            return
        seen = seen | {pair}
        route = f"{method.upper()} {path}"
        self._compare_enum(path, method, where, old.get("enum"), new.get("enum"))

        side = "request" if request else "response"
        old_properties = _mapping(old.get("properties"), f"base {where} properties")
        new_properties = _mapping(new.get("properties"), f"candidate {where} properties")
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_properties.keys() | new_properties.keys()):
            field = f"{where}.{name}"
            if name not in new_properties:
                self.add(
                    path, method, field, "property_removed", not request,
                    f"{route} {side} property {field} was removed",
                )
            elif name not in old_properties:
                required = request and name in new_required
                label = "required" if required else "optional"
                self.add(
                    path, method, field, "property_added", required,
                    f"{route} {side} added {label} property {field}",
                )
            else:
                if request and name in new_required and name not in old_required:
                    self.add(
                        path, method, field, "property_became_required", True,
                        f"{route} request now requires property {field}",
                    )
                self._compare_schema(
                    path, method, field, old_properties[name], new_properties[name],
                    request, seen,
                )

        if "items" in old and "items" in new:
            self._compare_schema(
                path, method, f"{where}[]", old["items"], new["items"], request, seen
            )

    def _compare_enum(
        self, path: str, method: str, where: str, old: object, new: object
    ) -> None:
        route = f"{method.upper()} {path}"
        if not isinstance(new, list):
            if isinstance(old, list):
                self.add(
                    path, method, where, "enum_widened", False,
                    f"{route} {where} is no longer restricted to an enum",
                )
            return
        if not isinstance(old, list):
            self.add(
                path, method, where, "enum_narrowed", True,
                f"{route} {where} is now restricted to {new!r}",
            )
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self.add(
                path, method, where, "enum_narrowed", True,
                f"{route} {where} no longer allows {removed!r}",
            )
        if added:
            self.add(
                path, method, where, "enum_widened", False,
                f"{route} {where} now also allows {added!r}",
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a mapping (for example from
            :func:`json.loads`).
        candidate: The proposed document, in the same form.

    Returns:
        A :class:`DiffReport` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is ``True``
        when any change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a path item, operation, parameter, response or
            schema container is malformed, or a ``$ref`` is not local or
            cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Comparison(base, candidate).run()
