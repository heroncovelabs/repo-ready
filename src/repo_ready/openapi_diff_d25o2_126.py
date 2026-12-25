"""Compare two OpenAPI 3.x documents and classify changes as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a
*candidate* OpenAPI document (as dicts) and returns an :class:`OpenApiDiff`
holding sorted :class:`ApiChange` records and a ``has_breaking_changes``
verdict suitable for a CI gate.

The comparison covers this subset of the specification:

* ``paths`` and their HTTP operations: a removed path or operation is
  breaking, an added one is not.
* Parameters, keyed by ``in`` and ``name`` and merged from path and
  operation level: a removed parameter, a new required parameter or one
  that became required is breaking; a new optional parameter or one that
  became optional is not.  Parameter schemas are compared like request
  schemas.
* ``requestBody``: becoming required or dropping a media type is breaking.
  Request schemas are compared field by field: a removed field, a new
  required field or a field that became required is breaking; a new
  optional field is not.
* ``responses``: a removed status code or media type is breaking, an added
  one is not.  Response schemas are compared field by field: a removed
  property, or one that stopped being required, is breaking; a new
  property is not.

In both request and response schemas a narrowed ``enum`` (values dropped,
or an enum introduced) and a changed ``type`` are breaking, while a widened
``enum`` is not.  Schemas are walked recursively through ``properties`` and
``items``, and local ``$ref`` pointers (``#/...``) are resolved against the
document they belong to.

Changes are sorted by path, method, location and kind, so the result only
depends on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "diff_openapi"]

#: HTTP methods recognised as operations under a path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``path`` and ``method`` identify the endpoint (``method`` is empty for
    path-level changes).  ``location`` points inside the operation, such as
    ``parameters[query:limit]`` or ``responses[200][application/json]#/properties/id``.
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
class OpenApiDiff:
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


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(document: Mapping, node: object, seen: frozenset[str] = frozenset()) -> tuple[Mapping, frozenset[str]]:
    """Follow local ``$ref`` pointers; return the target and the refs visited."""
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}, seen
        seen = seen | {ref}
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            target = _mapping(target).get(token)
        node = target
    return _mapping(node), seen


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(ApiChange(self.path, self.method, location, kind, breaking, message))

    def compare_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) | set(new_paths)):
            self.path, self.method = path, ""
            if path not in new_paths:
                self.add("", "path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.add("", "path_added", False, f"path {path} was added")
            else:
                old_item, _ = _resolve(self.base, old_paths[path])
                new_item, _ = _resolve(self.candidate, new_paths[path])
                self.compare_path_item(old_item, new_item)

    def compare_path_item(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            if method not in old_item and method not in new_item:
                continue
            self.method = method.upper()
            label = f"{self.method} {self.path}"
            if method not in new_item:
                self.add("", "operation_removed", True, f"operation {label} was removed")
            elif method not in old_item:
                self.add("", "operation_added", False, f"operation {label} was added")
            else:
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                self.compare_parameters(
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.compare_request_body(old_op.get("requestBody"), new_op.get("requestBody"))
                self.compare_responses(_mapping(old_op.get("responses")), _mapping(new_op.get("responses")))

    @staticmethod
    def parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Merge path-level and operation-level parameters, keyed by (in, name)."""
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in [*(item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter, _ = _resolve(document, raw)
            merged[(str(parameter.get("in", "")), str(parameter.get("name", "")))] = parameter
        return merged

    def compare_parameters(self, old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping]) -> None:
        for key in sorted(set(old) | set(new)):
            location = f"parameters[{key[0]}:{key[1]}]"
            if key not in new:
                self.add(location, "parameter_removed", True, f"{key[0]} parameter {key[1]!r} was removed")
                continue
            new_required = new[key].get("required") is True or key[0] == "path"
            if key not in old:
                if new_required:
                    self.add(location, "parameter_added", True, f"required {key[0]} parameter {key[1]!r} was added")
                else:
                    self.add(location, "parameter_added", False, f"optional {key[0]} parameter {key[1]!r} was added")
                continue
            old_required = old[key].get("required") is True or key[0] == "path"
            if new_required and not old_required:
                self.add(location, "parameter_required_added", True, f"{key[0]} parameter {key[1]!r} is now required")
            elif old_required and not new_required:
                self.add(location, "parameter_required_removed", False, f"{key[0]} parameter {key[1]!r} is no longer required")
            self.compare_schema(old[key].get("schema"), new[key].get("schema"), location + "#", _REQUEST)

    def compare_request_body(self, old_raw: object, new_raw: object) -> None:
        old_body, _ = _resolve(self.base, old_raw)
        new_body, _ = _resolve(self.candidate, new_raw)
        if old_body.get("required") is not True and new_body.get("required") is True:
            self.add("requestBody", "request_body_required_added", True, "request body is now required")
        self.compare_content(
            _mapping(old_body.get("content")), _mapping(new_body.get("content")), "requestBody", _REQUEST
        )

    def compare_responses(self, old: Mapping, new: Mapping) -> None:
        for status in sorted(set(map(str, old)) | set(map(str, new))):
            old_raw, new_raw = old.get(status, old.get(_int_key(status))), new.get(status, new.get(_int_key(status)))
            location = f"responses[{status}]"
            if new_raw is None:
                self.add(location, "response_removed", True, f"response status {status} was removed")
            elif old_raw is None:
                self.add(location, "response_added", False, f"response status {status} was added")
            else:
                old_response, _ = _resolve(self.base, old_raw)
                new_response, _ = _resolve(self.candidate, new_raw)
                self.compare_content(
                    _mapping(old_response.get("content")), _mapping(new_response.get("content")), location, _RESPONSE
                )

    def compare_content(self, old: Mapping, new: Mapping, location: str, direction: str) -> None:
        for media in sorted(set(old) | set(new)):
            media_location = f"{location}[{media}]"
            if media not in new:
                self.add(media_location, "media_type_removed", True, f"{direction} media type {media} was removed")
            elif media not in old:
                self.add(media_location, "media_type_added", False, f"{direction} media type {media} was added")
            else:
                self.compare_schema(
                    _mapping(old[media]).get("schema"), _mapping(new[media]).get("schema"), media_location + "#", direction
                )

    def compare_schema(
        self,
        old_raw: object,
        new_raw: object,
        location: str,
        direction: str,
        old_seen: frozenset[str] = frozenset(),
        new_seen: frozenset[str] = frozenset(),
    ) -> None:
        old, old_seen = _resolve(self.base, old_raw, old_seen)
        new, new_seen = _resolve(self.candidate, new_raw, new_seen)
        self.compare_type(old, new, location)
        self.compare_enum(old, new, location)
        self.compare_properties(old, new, location, direction, old_seen, new_seen)
        if isinstance(old.get("items"), Mapping) and isinstance(new.get("items"), Mapping):
            self.compare_schema(old["items"], new["items"], location + "/items", direction, old_seen, new_seen)

    def compare_type(self, old: Mapping, new: Mapping, location: str) -> None:
        old_type, new_type = old.get("type"), new.get("type")
        if old_type != new_type and new_type is not None:
            self.add(location, "type_changed", True, f"{location} type changed from {old_type!r} to {new_type!r}")

    def compare_enum(self, old: Mapping, new: Mapping, location: str) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if new_enum is None:
            if old_enum is not None:
                self.add(location, "enum_widened", False, f"{location} is no longer restricted to an enum")
            return
        if old_enum is None:
            self.add(location, "enum_narrowed", True, f"{location} is now restricted to an enum")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            dropped = ", ".join(sorted(old_values - new_values))
            self.add(location, "enum_narrowed", True, f"{location} enum dropped {dropped}")
        if new_values - old_values:
            added = ", ".join(sorted(new_values - old_values))
            self.add(location, "enum_widened", False, f"{location} enum added {added}")

    def compare_properties(
        self,
        old: Mapping,
        new: Mapping,
        location: str,
        direction: str,
        old_seen: frozenset[str],
        new_seen: frozenset[str],
    ) -> None:
        old_properties, new_properties = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        for name in sorted(set(old_properties) | set(new_properties)):
            field = f"{location}/properties/{name}"
            if name not in new_properties:
                self.add(field, "property_removed", True, f"{direction} property {field} was removed")
            elif name not in old_properties:
                required = direction == _REQUEST and name in new_required
                qualifier = "required" if required else "optional"
                self.add(field, "property_added", required, f"{qualifier} {direction} property {field} was added")
            else:
                if name in new_required and name not in old_required:
                    self.add(field, "required_added", direction == _REQUEST, f"{direction} property {field} is now required")
                elif name in old_required and name not in new_required:
                    self.add(
                        field, "required_removed", direction == _RESPONSE,
                        f"{direction} property {field} is no longer required",
                    )
                self.compare_schema(
                    old_properties[name], new_properties[name], field, direction, old_seen, new_seen
                )


def _int_key(status: str) -> object:
    """YAML loaders often turn status codes into ints; accept both forms."""
    return int(status) if status.isdigit() else status


def _sort_key(change: ApiChange) -> tuple[str, str, str, str, str]:
    return (change.path, change.method, change.location, change.kind, change.message)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and classify every change.

    Args:
        base: The currently published OpenAPI 3.x document.
        candidate: The proposed OpenAPI 3.x document.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is ``True`` when any change could
        break existing clients.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
