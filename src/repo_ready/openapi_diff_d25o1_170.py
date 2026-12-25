"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
document (already parsed into dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`ApiChange` per difference plus the
``has_breaking_changes`` gate verdict.

The comparison covers a subset of the specification:

* ``paths`` and their HTTP methods (operations);
* parameters, keyed by ``in`` and ``name`` (path-level parameters are merged
  with operation-level ones, which take precedence);
* ``requestBody`` content schemas;
* ``responses`` status codes and their content schemas.

Schemas are compared recursively through ``properties`` and ``items``.
Local ``$ref`` pointers (``#/components/...``) are resolved against the
document that holds them; recursive references are visited once.

A change is *breaking* when a client written against the base document may
stop working against the candidate:

``path_removed`` / ``operation_removed`` (breaking)
    A whole path, or one HTTP method of a kept path, is gone.
``parameter_removed`` (breaking)
    A parameter is gone.
``parameter_added`` (breaking only when required)
    A new parameter; optional ones are additive.
``parameter_required`` (breaking) / ``parameter_optional``
    A kept parameter became required or optional.
``request_body_removed`` (breaking) / ``request_body_added`` (breaking only
when required) / ``request_body_required`` (breaking)
    The request body disappeared, appeared, or became required.
``media_type_removed`` (breaking) / ``media_type_added``
    A content type of a request body or response was dropped or added.
``response_removed`` (breaking) / ``response_added``
    A response status code was dropped or added.
``property_removed`` (breaking)
    A schema property is gone.
``property_added`` (breaking only for required request properties)
    A new schema property; optional properties are additive.
``required_added`` / ``required_removed``
    A kept property joined or left ``required``.  Joining is breaking in
    requests (clients must now send it); leaving is breaking in responses
    (clients can no longer rely on it).
``type_changed`` (breaking)
    A declared ``type`` changed.
``enum_narrowed`` (breaking) / ``enum_widened``
    ``enum`` lost or gained values, or was introduced or dropped.

Every change carries the API ``path``, the upper-case HTTP ``method`` (empty
for whole-path changes) and a ``location`` inside the operation such as
``parameter query:limit`` or ``response 200 application/json#/properties/id``.
Changes are sorted by those fields and then ``kind``, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys of an OpenAPI path item.
HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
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
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _deref(document: Mapping, node: object) -> tuple[object, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref used."""
    last_ref = None
    visited: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in visited:
            break
        visited.add(ref)
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"unresolvable $ref {ref!r}")
            target = target[token]
        node, last_ref = target, ref
    return node, last_ref


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _parameter_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, path: str, method: str, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(ApiChange(path, method.upper(), location, kind, breaking, message))

    def compare_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) - set(new_paths)):
            self.add(path, "", "", "path_removed", True, f"path {path} was removed")
        for path in sorted(set(new_paths) - set(old_paths)):
            self.add(path, "", "", "path_added", False, f"path {path} was added")
        for path in sorted(set(old_paths) & set(new_paths)):
            old_item = _mapping(_deref(self.base, old_paths[path])[0])
            new_item = _mapping(_deref(self.candidate, new_paths[path])[0])
            self.compare_path_item(path, old_item, new_item)

    def compare_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            endpoint = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add(path, method, "", "operation_removed", True, f"{endpoint} was removed")
            elif method in new_item and method not in old_item:
                self.add(path, method, "", "operation_added", False, f"{endpoint} was added")
            elif method in old_item:
                old_operation = _mapping(old_item[method])
                new_operation = _mapping(new_item[method])
                self.compare_parameters(
                    path, method,
                    self.parameters(self.base, old_item, old_operation),
                    self.parameters(self.candidate, new_item, new_operation),
                )
                self.compare_request_body(path, method, old_operation, new_operation)
                self.compare_responses(path, method, old_operation, new_operation)

    @staticmethod
    def parameters(document: Mapping, path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in [*(path_item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter = _deref(document, raw)[0]
            if isinstance(parameter, Mapping) and "name" in parameter and "in" in parameter:
                merged[(str(parameter["in"]), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(
        self,
        path: str,
        method: str,
        old_parameters: dict[tuple[str, str], Mapping],
        new_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(set(old_parameters) | set(new_parameters)):
            location = f"parameter {key[0]}:{key[1]}"
            old, new = old_parameters.get(key), new_parameters.get(key)
            if new is None:
                self.add(path, method, location, "parameter_removed", True, f"{location} was removed")
            elif old is None:
                required = _parameter_required(new)
                state = "required" if required else "optional"
                self.add(path, method, location, "parameter_added", required, f"{state} {location} was added")
            else:
                was_required, is_required = _parameter_required(old), _parameter_required(new)
                if is_required and not was_required:
                    self.add(path, method, location, "parameter_required", True, f"{location} is now required")
                elif was_required and not is_required:
                    self.add(path, method, location, "parameter_optional", False, f"{location} is now optional")
                self.compare_schema(
                    path, method, location + "#", old.get("schema"), new.get("schema"), _REQUEST, frozenset()
                )

    def compare_request_body(self, path: str, method: str, old_operation: Mapping, new_operation: Mapping) -> None:
        old_body = _deref(self.base, old_operation.get("requestBody"))[0]
        new_body = _deref(self.candidate, new_operation.get("requestBody"))[0]
        if not isinstance(old_body, Mapping) and not isinstance(new_body, Mapping):
            return
        if not isinstance(new_body, Mapping):
            self.add(path, method, _REQUEST, "request_body_removed", True, "request body was removed")
            return
        is_required = new_body.get("required") is True
        if not isinstance(old_body, Mapping):
            state = "required" if is_required else "optional"
            self.add(path, method, _REQUEST, "request_body_added", is_required, f"{state} request body was added")
            return
        if is_required and old_body.get("required") is not True:
            self.add(path, method, _REQUEST, "request_body_required", True, "request body is now required")
        self.compare_content(path, method, _REQUEST, old_body, new_body, _REQUEST)

    def compare_responses(self, path: str, method: str, old_operation: Mapping, new_operation: Mapping) -> None:
        old_responses = {str(code): body for code, body in _mapping(old_operation.get("responses")).items()}
        new_responses = {str(code): body for code, body in _mapping(new_operation.get("responses")).items()}
        for code in sorted(set(old_responses) | set(new_responses)):
            location = f"response {code}"
            if code not in new_responses:
                self.add(path, method, location, "response_removed", True, f"{location} was removed")
            elif code not in old_responses:
                self.add(path, method, location, "response_added", False, f"{location} was added")
            else:
                old_response = _mapping(_deref(self.base, old_responses[code])[0])
                new_response = _mapping(_deref(self.candidate, new_responses[code])[0])
                self.compare_content(path, method, location, old_response, new_response, _RESPONSE)

    def compare_content(
        self, path: str, method: str, location: str, old_owner: Mapping, new_owner: Mapping, direction: str
    ) -> None:
        old_content = _mapping(old_owner.get("content"))
        new_content = _mapping(new_owner.get("content"))
        for media_type in sorted(set(old_content) | set(new_content)):
            media_location = f"{location} {media_type}"
            if media_type not in new_content:
                self.add(path, method, media_location, "media_type_removed", True, f"{media_location} was removed")
            elif media_type not in old_content:
                self.add(path, method, media_location, "media_type_added", False, f"{media_location} was added")
            else:
                self.compare_schema(
                    path, method, media_location + "#",
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    direction, frozenset(),
                )

    def compare_schema(
        self,
        path: str,
        method: str,
        location: str,
        old: object,
        new: object,
        direction: str,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old, old_ref = _deref(self.base, old)
        new, new_ref = _deref(self.candidate, new)
        if old_ref or new_ref:
            if (old_ref, new_ref) in seen:
                return
            seen = seen | {(old_ref, new_ref)}
        # No equality shortcut: identical ``$ref`` text may point at schemas
        # that differ between the two documents.
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(
                path, method, location, "type_changed", True,
                f"{location} type changed from {_canonical(old_type)} to {_canonical(new_type)}",
            )
        self.compare_enum(path, method, location, old.get("enum"), new.get("enum"))
        self.compare_properties(path, method, location, old, new, direction, seen)
        if "items" in old and "items" in new:
            self.compare_schema(path, method, location + "/items", old["items"], new["items"], direction, seen)

    def compare_enum(self, path: str, method: str, location: str, old_enum: object, new_enum: object) -> None:
        if old_enum is None and new_enum is None:
            return
        if new_enum is None:
            self.add(path, method, location, "enum_widened", False, f"{location} no longer restricts values to an enum")
            return
        if old_enum is None:
            self.add(path, method, location, "enum_narrowed", True, f"{location} is now restricted to an enum")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            dropped = ", ".join(sorted(old_values - new_values))
            self.add(path, method, location, "enum_narrowed", True, f"{location} enum dropped {dropped}")
        if new_values - old_values:
            added = ", ".join(sorted(new_values - old_values))
            self.add(path, method, location, "enum_widened", False, f"{location} enum added {added}")

    def compare_properties(
        self,
        path: str,
        method: str,
        location: str,
        old: Mapping,
        new: Mapping,
        direction: str,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())

        for name in sorted(set(old_properties) | set(new_properties)):
            property_location = f"{location}/properties/{name}"
            if name not in new_properties:
                self.add(path, method, property_location, "property_removed", True, f"{property_location} was removed")
                continue
            if name not in old_properties:
                required = name in new_required
                state = "required" if required else "optional"
                self.add(
                    path, method, property_location, "property_added", required and direction == _REQUEST,
                    f"{state} {property_location} was added",
                )
                continue
            if name in new_required and name not in old_required:
                self.add(
                    path, method, property_location, "required_added", direction == _REQUEST,
                    f"{property_location} is now required",
                )
            elif name in old_required and name not in new_required:
                self.add(
                    path, method, property_location, "required_removed", direction == _RESPONSE,
                    f"{property_location} is no longer required",
                )
            self.compare_schema(
                path, method, property_location, old_properties[name], new_properties[name], direction, seen
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The published OpenAPI 3.x document, parsed into a mapping.
        candidate: The proposed document, in the same form.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is ``True`` when any change
        is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a local ``$ref`` cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes)))
