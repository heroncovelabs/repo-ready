"""Compare two OpenAPI 3.x documents and classify changes as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
OpenAPI document (as parsed dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`ApiChange` per difference and a ``has_breaking_changes``
gate verdict.

The comparison covers this subset of the specification:

* ``paths`` and their HTTP methods (operations);
* operation parameters, merged with path-level parameters and keyed by
  ``in`` and ``name``;
* ``requestBody`` media types and their schemas;
* ``responses`` status codes, media types and their schemas.

Schemas are compared recursively through ``properties`` and ``items``, with
``type``, ``enum`` and ``required`` checked at every level.  Local ``$ref``
pointers (``#/components/...``) are resolved against their own document;
other references are compared as opaque nodes.

A change is *breaking* when a client written against the base document may
stop working with the candidate:

* removed paths, operations, parameters, request bodies, media types,
  response status codes and schema properties;
* new required parameters, request bodies or request properties, and
  existing request parameters or properties becoming required;
* response properties that are no longer required;
* narrowed enums and changed types.

Additive optional parameters and fields, new paths, operations, response
codes and media types, widened enums, and relaxed request requirements are
non-breaking.

Changes are sorted by path, method, location, kind and message, so the
result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiffReport", "diff_openapi"]

#: Operation keys of an OpenAPI path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the upper-case HTTP method, or ``""`` for a change to a
    whole path.  ``location`` names the changed element inside the
    operation, such as ``parameters[query:limit]`` or
    ``requestBody[application/json].address.city`` (``[]`` stands for array
    ``items``); it is ``""`` for a path or operation change.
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
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _ref(node: object) -> str | None:
    if isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        return node["$ref"]
    return None


def _resolve(spec: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node``; stop at unresolvable ones."""
    seen: set[str] = set()
    while (ref := _ref(node)) is not None and ref.startswith("#/") and ref not in seen:
        seen.add(ref)
        target: object = spec
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                return node
            target = target[token]
        node = target
    return node


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, endpoint: tuple[str, str], location: str, kind: str, breaking: bool, message: str) -> None:
        path, method = endpoint
        self.changes.append(ApiChange(path, method, location, kind, breaking, message))

    def compare_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) | set(new_paths)):
            endpoint = (path, "")
            if path not in new_paths:
                self.add(endpoint, "", "path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.add(endpoint, "", "path_added", False, f"path {path} was added")
            else:
                self.compare_operations(
                    path,
                    _mapping(_resolve(self.base, old_paths[path])),
                    _mapping(_resolve(self.candidate, new_paths[path])),
                )

    def compare_operations(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            if old_op is None and new_op is None:
                continue
            endpoint = (path, method.upper())
            name = f"{method.upper()} {path}"
            if new_op is None:
                self.add(endpoint, "", "operation_removed", True, f"{name} was removed")
            elif old_op is None:
                self.add(endpoint, "", "operation_added", False, f"{name} was added")
            else:
                old_op, new_op = _mapping(old_op), _mapping(new_op)
                self.compare_parameters(
                    endpoint,
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.compare_request_body(
                    endpoint,
                    _resolve(self.base, old_op.get("requestBody")),
                    _resolve(self.candidate, new_op.get("requestBody")),
                )
                self.compare_responses(endpoint, _mapping(old_op.get("responses")), _mapping(new_op.get("responses")))

    @staticmethod
    def parameters(spec: Mapping, item: Mapping, operation: Mapping) -> dict[str, Mapping]:
        """Return path-level and operation parameters keyed ``in:name``."""
        merged: dict[str, Mapping] = {}
        for source in (item.get("parameters"), operation.get("parameters")):
            for raw in source or ():
                parameter = _mapping(_resolve(spec, raw))
                if "name" in parameter:
                    merged[f"{parameter.get('in', '')}:{parameter['name']}"] = parameter
        return merged

    def compare_parameters(
        self, endpoint: tuple[str, str], old: dict[str, Mapping], new: dict[str, Mapping]
    ) -> None:
        for key in sorted(set(old) | set(new)):
            location = f"parameters[{key}]"
            if key not in new:
                self.add(endpoint, location, "parameter_removed", True, f"parameter {key} was removed")
                continue
            new_required = new[key].get("required") is True
            if key not in old:
                if new_required:
                    self.add(endpoint, location, "required_parameter_added", True, f"required parameter {key} was added")
                else:
                    self.add(endpoint, location, "parameter_added", False, f"optional parameter {key} was added")
                continue
            old_required = old[key].get("required") is True
            if new_required and not old_required:
                self.add(endpoint, location, "required_added", True, f"parameter {key} is now required")
            elif old_required and not new_required:
                self.add(endpoint, location, "required_removed", False, f"parameter {key} is no longer required")
            self.compare_schema(endpoint, location, old[key].get("schema"), new[key].get("schema"), _REQUEST)

    def compare_request_body(self, endpoint: tuple[str, str], old: object, new: object) -> None:
        if old is None and new is None:
            return
        if new is None:
            self.add(endpoint, "requestBody", "request_body_removed", True, "request body was removed")
            return
        new_required = _mapping(new).get("required") is True
        if old is None:
            state = "required" if new_required else "optional"
            self.add(endpoint, "requestBody", "request_body_added", new_required, f"{state} request body was added")
            return
        old_required = _mapping(old).get("required") is True
        if new_required and not old_required:
            self.add(endpoint, "requestBody", "required_added", True, "request body is now required")
        elif old_required and not new_required:
            self.add(endpoint, "requestBody", "required_removed", False, "request body is no longer required")
        self.compare_content(
            endpoint, "requestBody", _mapping(_mapping(old).get("content")), _mapping(_mapping(new).get("content")), _REQUEST
        )

    def compare_responses(self, endpoint: tuple[str, str], old: Mapping, new: Mapping) -> None:
        old_codes = {str(code): response for code, response in old.items()}
        new_codes = {str(code): response for code, response in new.items()}
        for code in sorted(set(old_codes) | set(new_codes)):
            location = f"responses[{code}]"
            if code not in new_codes:
                self.add(endpoint, location, "response_removed", True, f"response {code} was removed")
            elif code not in old_codes:
                self.add(endpoint, location, "response_added", False, f"response {code} was added")
            else:
                old_response = _mapping(_resolve(self.base, old_codes[code]))
                new_response = _mapping(_resolve(self.candidate, new_codes[code]))
                self.compare_content(
                    endpoint, location, _mapping(old_response.get("content")), _mapping(new_response.get("content")), _RESPONSE
                )

    def compare_content(
        self, endpoint: tuple[str, str], location: str, old: Mapping, new: Mapping, direction: str
    ) -> None:
        for media_type in sorted(set(old) | set(new)):
            media_location = f"{location}[{media_type}]"
            if media_type not in new:
                self.add(endpoint, media_location, "media_type_removed", True, f"media type {media_type} was removed")
            elif media_type not in old:
                self.add(endpoint, media_location, "media_type_added", False, f"media type {media_type} was added")
            else:
                self.compare_schema(
                    endpoint,
                    media_location,
                    _mapping(old[media_type]).get("schema"),
                    _mapping(new[media_type]).get("schema"),
                    direction,
                )

    def compare_schema(
        self,
        endpoint: tuple[str, str],
        location: str,
        old: object,
        new: object,
        direction: str,
        visiting: frozenset[tuple[str | None, str | None]] = frozenset(),
    ) -> None:
        refs = (_ref(old), _ref(new))
        if refs != (None, None):
            if refs in visiting:
                return
            visiting = visiting | {refs}
        old = _mapping(_resolve(self.base, old))
        new = _mapping(_resolve(self.candidate, new))
        if old.get("type") != new.get("type"):
            self.add(
                endpoint, location, "type_changed", True,
                f"{location} type changed from {old.get('type')} to {new.get('type')}",
            )
        self.compare_enum(endpoint, location, old.get("enum"), new.get("enum"))
        self.compare_properties(endpoint, location, old, new, direction, visiting)
        if "items" in old and "items" in new:
            self.compare_schema(endpoint, f"{location}[]", old["items"], new["items"], direction, visiting)

    def compare_enum(self, endpoint: tuple[str, str], location: str, old: object, new: object) -> None:
        if old is None and new is None:
            return
        if new is None:
            self.add(endpoint, location, "enum_widened", False, f"{location} is no longer restricted to an enum")
            return
        if old is None:
            self.add(endpoint, location, "enum_narrowed", True, f"{location} is now restricted to an enum")
            return
        old_values = {_canonical(value) for value in old}
        new_values = {_canonical(value) for value in new}
        if removed := sorted(old_values - new_values):
            self.add(endpoint, location, "enum_narrowed", True, f"{location} enum dropped {', '.join(removed)}")
        if added := sorted(new_values - old_values):
            self.add(endpoint, location, "enum_widened", False, f"{location} enum added {', '.join(added)}")

    def compare_properties(
        self,
        endpoint: tuple[str, str],
        location: str,
        old: Mapping,
        new: Mapping,
        direction: str,
        visiting: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        is_request = direction == _REQUEST

        for name in sorted(set(old_properties) | set(new_properties)):
            field = f"{location}.{name}"
            if name not in new_properties:
                self.add(endpoint, field, "property_removed", True, f"{direction} field {field} was removed")
            elif name not in old_properties:
                if is_request and name in new_required:
                    self.add(endpoint, field, "required_property_added", True, f"required request field {field} was added")
                else:
                    self.add(endpoint, field, "property_added", False, f"optional {direction} field {field} was added")
            else:
                if name in new_required and name not in old_required:
                    self.add(endpoint, field, "required_added", is_request, f"{direction} field {field} is now required")
                elif name in old_required and name not in new_required:
                    self.add(
                        endpoint, field, "required_removed", not is_request,
                        f"{direction} field {field} is no longer required",
                    )
                self.compare_schema(endpoint, field, old_properties[name], new_properties[name], direction, visiting)


def _sort_key(change: ApiChange) -> tuple[str, ...]:
    return (change.path, change.method, change.location, change.kind, change.message)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The published OpenAPI 3.x document, as a parsed mapping.
        candidate: The proposed document, in the same form.

    Returns:
        A report whose ``changes`` are sorted by path, method, location,
        kind and message, and whose ``has_breaking_changes`` is ``True`` when
        any change is breaking.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
