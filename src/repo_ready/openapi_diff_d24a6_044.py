"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` holding one :class:`ApiChange` per difference plus a
``has_breaking_changes`` gate verdict.

The supported subset is ``paths``, the HTTP methods under each path item,
``parameters`` (path-level and operation-level, keyed by ``in`` and ``name``),
``requestBody`` and ``responses`` keyed by status code.  Schemas found under
``content`` are compared per media type present in both documents, recursing
into ``properties`` and ``items``.  Local ``$ref`` pointers (``#/...``) are
resolved against the document they appear in.

A change is *breaking* when a client written against the base document may
stop working against the candidate:

``endpoint_removed`` (breaking) / ``endpoint_added``
    An operation (path + method) disappeared or appeared.
``parameter_added``
    Breaking when the new parameter is required.
``parameter_became_required`` (breaking) / ``parameter_became_optional``
``parameter_removed``
    Not breaking: the server simply stops reading it.
``request_body_added``
    Breaking when the new body is required.
``request_body_became_required`` (breaking) / ``request_body_removed``
``response_removed`` (breaking) / ``response_added``
    A response status code disappeared or appeared.
``property_added``
    Breaking for a new required request field; additive optional request
    fields and new response fields are not breaking.
``property_removed``
    Breaking in responses (clients may read it), not in requests.
``property_became_required`` / ``property_became_optional``
    Breaking when a request field becomes required or a response field
    becomes optional (it may now be absent).
``enum_narrowed`` (breaking) / ``enum_widened``
    ``enum`` lost or gained values, or was introduced or dropped.  Widening
    is breaking in responses, where clients may meet unknown values.
``type_changed`` (breaking)
    A schema's declared ``type`` changed.

Changes are sorted by path, method, location, kind and message, so the result
depends only on the documents' contents.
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

#: Path item keys that hold operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``location`` is a slash-separated pointer inside the operation, such as
    ``parameters/query/limit`` or
    ``requestBody/content/application/json/schema/properties/owner``; it is
    empty for endpoint-level changes.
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


def _resolve(spec: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` until a non-reference."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return node
        seen.add(ref)
        target: object = spec
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                return node
            target = target[token]
        node = target
    return node


def _is_required_parameter(parameter: Mapping) -> bool:
    return parameter.get("required") is True or parameter.get("in") == "path"


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, path: str, method: str, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(ApiChange(path, method, location, kind, breaking, message))

    def operations(self, spec: Mapping, path_item: object) -> dict[str, tuple[Mapping, dict]]:
        """Map each method to its operation and merged ``(in, name)`` parameters."""
        path_item = _mapping(_resolve(spec, path_item))
        shared = self.parameters(spec, path_item.get("parameters"))
        operations = {}
        for method in HTTP_METHODS:
            operation = path_item.get(method)
            if isinstance(operation, Mapping):
                parameters = {**shared, **self.parameters(spec, operation.get("parameters"))}
                operations[method] = (operation, parameters)
        return operations

    @staticmethod
    def parameters(spec: Mapping, declared: object) -> dict[tuple[str, str], Mapping]:
        parameters = {}
        for parameter in declared if isinstance(declared, list) else ():
            parameter = _resolve(spec, parameter)
            if isinstance(parameter, Mapping) and "name" in parameter and "in" in parameter:
                parameters[(str(parameter["in"]), str(parameter["name"]))] = parameter
        return parameters

    def run(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            old_operations = self.operations(self.base, base_paths.get(path))
            new_operations = self.operations(self.candidate, candidate_paths.get(path))
            for method in sorted(set(old_operations) | set(new_operations)):
                endpoint = f"{method.upper()} {path}"
                if method not in new_operations:
                    self.add(path, method, "", "endpoint_removed", True, f"{endpoint} was removed")
                elif method not in old_operations:
                    self.add(path, method, "", "endpoint_added", False, f"{endpoint} was added")
                else:
                    old_operation, old_parameters = old_operations[method]
                    new_operation, new_parameters = new_operations[method]
                    self.compare_parameters(path, method, old_parameters, new_parameters)
                    self.compare_request_body(path, method, old_operation, new_operation)
                    self.compare_responses(path, method, old_operation, new_operation)

    def compare_parameters(self, path: str, method: str, old: dict, new: dict) -> None:
        endpoint = f"{method.upper()} {path}"
        for key in sorted(set(old) | set(new)):
            location = f"parameters/{key[0]}/{key[1]}"
            label = f"{endpoint} {key[0]} parameter {key[1]!r}"
            if key not in new:
                self.add(path, method, location, "parameter_removed", False, f"{label} was removed")
            elif key not in old:
                required = _is_required_parameter(new[key])
                state = "required" if required else "optional"
                self.add(path, method, location, "parameter_added", required, f"{label} was added as {state}")
            else:
                before, after = _is_required_parameter(old[key]), _is_required_parameter(new[key])
                if after and not before:
                    self.add(path, method, location, "parameter_became_required", True, f"{label} is now required")
                elif before and not after:
                    self.add(path, method, location, "parameter_became_optional", False, f"{label} is now optional")
                self.compare_schema(
                    path, method, old[key].get("schema"), new[key].get("schema"), _REQUEST, f"{location}/schema"
                )

    def compare_request_body(self, path: str, method: str, old_operation: Mapping, new_operation: Mapping) -> None:
        endpoint = f"{method.upper()} {path}"
        old_body = _resolve(self.base, old_operation.get("requestBody"))
        new_body = _resolve(self.candidate, new_operation.get("requestBody"))
        if not isinstance(old_body, Mapping) and not isinstance(new_body, Mapping):
            return
        if not isinstance(new_body, Mapping):
            self.add(path, method, "requestBody", "request_body_removed", False, f"{endpoint} request body was removed")
            return
        required = new_body.get("required") is True
        if not isinstance(old_body, Mapping):
            state = "required" if required else "optional"
            self.add(
                path, method, "requestBody", "request_body_added", required,
                f"{endpoint} request body was added as {state}",
            )
            return
        if required and old_body.get("required") is not True:
            self.add(
                path, method, "requestBody", "request_body_became_required", True,
                f"{endpoint} request body is now required",
            )
        self.compare_content(path, method, old_body, new_body, _REQUEST, "requestBody")

    def compare_responses(self, path: str, method: str, old_operation: Mapping, new_operation: Mapping) -> None:
        endpoint = f"{method.upper()} {path}"
        old_responses = {str(status): body for status, body in _mapping(old_operation.get("responses")).items()}
        new_responses = {str(status): body for status, body in _mapping(new_operation.get("responses")).items()}
        for status in sorted(set(old_responses) | set(new_responses)):
            location = f"responses/{status}"
            if status not in new_responses:
                self.add(path, method, location, "response_removed", True, f"{endpoint} response {status} was removed")
            elif status not in old_responses:
                self.add(path, method, location, "response_added", False, f"{endpoint} response {status} was added")
            else:
                old_response = _mapping(_resolve(self.base, old_responses[status]))
                new_response = _mapping(_resolve(self.candidate, new_responses[status]))
                self.compare_content(path, method, old_response, new_response, _RESPONSE, location)

    def compare_content(
        self, path: str, method: str, old: Mapping, new: Mapping, direction: str, location: str
    ) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media_type in sorted(set(old_content) & set(new_content)):
            self.compare_schema(
                path, method,
                _mapping(old_content[media_type]).get("schema"),
                _mapping(new_content[media_type]).get("schema"),
                direction, f"{location}/content/{media_type}/schema",
            )

    def compare_schema(
        self, path: str, method: str, old: object, new: object, direction: str, location: str,
        seen: frozenset = frozenset(),
    ) -> None:
        refs = (_mapping(old).get("$ref"), _mapping(new).get("$ref"))
        if refs != (None, None):
            if refs in seen:
                return
            seen = seen | {refs}
        old, new = _resolve(self.base, old), _resolve(self.candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(
                path, method, location, "type_changed", True,
                f"{location} type changed from {old_type} to {new_type}",
            )
        self.compare_enum(path, method, old, new, direction, location)
        self.compare_properties(path, method, old, new, direction, location, seen)
        self.compare_schema(path, method, old.get("items"), new.get("items"), direction, f"{location}/items", seen)

    def compare_enum(
        self, path: str, method: str, old: Mapping, new: Mapping, direction: str, location: str
    ) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is None and new_enum is None:
            return
        widen_breaks = direction == _RESPONSE
        if new_enum is None:
            self.add(path, method, location, "enum_widened", widen_breaks, f"{location} no longer restricts values")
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
            self.add(path, method, location, "enum_widened", widen_breaks, f"{location} enum added {added}")

    def compare_properties(
        self, path: str, method: str, old: Mapping, new: Mapping, direction: str, location: str, seen: frozenset
    ) -> None:
        old_properties, new_properties = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        is_request = direction == _REQUEST
        for name in sorted(set(old_properties) | set(new_properties)):
            property_location = f"{location}/properties/{name}"
            label = f"{direction} property {property_location}"
            if name not in new_properties:
                self.add(path, method, property_location, "property_removed", not is_request, f"{label} was removed")
            elif name not in old_properties:
                required = name in new_required
                state = "required" if required else "optional"
                self.add(
                    path, method, property_location, "property_added", is_request and required,
                    f"{label} was added as {state}",
                )
            else:
                before, after = name in old_required, name in new_required
                if after and not before:
                    self.add(
                        path, method, property_location, "property_became_required", is_request,
                        f"{label} is now required",
                    )
                elif before and not after:
                    self.add(
                        path, method, property_location, "property_became_optional", not is_request,
                        f"{label} is now optional",
                    )
                self.compare_schema(
                    path, method, old_properties[name], new_properties[name], direction, property_location, seen
                )


def _sort_key(change: ApiChange) -> tuple:
    return (change.path, change.method, change.location, change.kind, change.message)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` document to the ``candidate``.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed OpenAPI 3.x document, as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location, kind
        and message, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, spec in (("base", base), ("candidate", candidate)):
        if not isinstance(spec, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(spec).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
