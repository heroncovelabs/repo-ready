"""Compare two OpenAPI 3.x documents and flag breaking API changes.

Pure standard library.  :func:`diff_openapi` walks a *base* and a
*candidate* OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` holding one :class:`ApiChange` per difference plus
a ``has_breaking_changes`` gate verdict.

Only a subset of the specification is compared:

* ``paths`` and their HTTP methods: a removed endpoint is breaking, an added
  one is not.
* Parameters (path-level and operation-level, keyed by ``in`` and ``name``):
  a removed parameter, a new required parameter or a parameter that became
  required is breaking; a new optional parameter is not.
* ``requestBody`` schemas: a removed field, a new required field or a field
  that became required is breaking; a new optional field is not.
* ``responses``: a removed status code or a removed response property is
  breaking; an added status code or property is not.
* In any compared schema, a narrowed ``enum`` or a changed ``type`` is
  breaking; a widened ``enum`` is not.  Schemas are compared recursively
  through ``properties`` and ``items``.

Local ``$ref`` pointers (``#/components/...``) are resolved; recursive
schemas are compared once per pair of references.  Combinators such as
``allOf`` are not interpreted.

Changes are sorted by URL path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiffReport", "diff_openapi"]

#: Operation keys of a path item, in specification order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_Endpoint = tuple[str, str]


@dataclass(frozen=True, order=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``path`` is the URL template (``/pets/{id}``) and ``method`` the upper-case
    HTTP method.  ``location`` names the element inside the operation, such
    as ``parameters[query:limit]``, ``requestBody[application/json].owner.name``
    or ``responses[200][application/json].tags[]``; it is ``operation`` for
    endpoint-level changes.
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


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _resolve(spec: Mapping, node: object) -> tuple[object, str | None]:
    """Follow a local ``$ref`` in ``node``; return the target and the reference."""
    ref = node.get("$ref") if isinstance(node, Mapping) else None
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return node, None
    target: object = spec
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(target, Mapping) or token not in target:
            raise ValueError(f"unresolvable $ref {ref!r}")
        target = target[token]
    return target, ref


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, endpoint: _Endpoint, location: str, kind: str, breaking: bool, message: str) -> None:
        path, method = endpoint
        self.changes.append(ApiChange(path, method, location, kind, breaking, message))

    def compare_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) | set(new_paths)):
            old_item = _mapping(_resolve(self.base, old_paths.get(path))[0])
            new_item = _mapping(_resolve(self.candidate, new_paths.get(path))[0])
            for method in HTTP_METHODS:
                old_op, new_op = old_item.get(method), new_item.get(method)
                if old_op is None and new_op is None:
                    continue
                endpoint = (path, method.upper())
                if new_op is None:
                    self.add(endpoint, "operation", "endpoint_removed", True, f"{method.upper()} {path} was removed")
                elif old_op is None:
                    self.add(endpoint, "operation", "endpoint_added", False, f"{method.upper()} {path} was added")
                else:
                    self.compare_parameters(endpoint, old_item, _mapping(old_op), new_item, _mapping(new_op))
                    self.compare_request_body(endpoint, _mapping(old_op), _mapping(new_op))
                    self.compare_responses(endpoint, _mapping(old_op), _mapping(new_op))

    @staticmethod
    def parameters(spec: Mapping, path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        params: dict[tuple[str, str], Mapping] = {}
        for raw in (*(path_item.get("parameters") or ()), *(operation.get("parameters") or ())):
            param = _resolve(spec, raw)[0]
            if isinstance(param, Mapping) and "name" in param and "in" in param:
                params[(str(param["in"]), str(param["name"]))] = param
        return params

    def compare_parameters(
        self, endpoint: _Endpoint, old_item: Mapping, old_op: Mapping, new_item: Mapping, new_op: Mapping
    ) -> None:
        old_params = self.parameters(self.base, old_item, old_op)
        new_params = self.parameters(self.candidate, new_item, new_op)
        for key in sorted(set(old_params) | set(new_params)):
            location = f"parameters[{key[0]}:{key[1]}]"
            old_param, new_param = old_params.get(key), new_params.get(key)
            if new_param is None:
                self.add(endpoint, location, "parameter_removed", True, f"{location} was removed")
                continue
            new_required = bool(new_param.get("required")) or key[0] == "path"
            if old_param is None:
                state = "required" if new_required else "optional"
                self.add(endpoint, location, "parameter_added", new_required, f"{location} was added as {state}")
                continue
            old_required = bool(old_param.get("required")) or key[0] == "path"
            if new_required and not old_required:
                self.add(endpoint, location, "parameter_required", True, f"{location} is now required")
            elif old_required and not new_required:
                self.add(endpoint, location, "parameter_optional", False, f"{location} is no longer required")
            self.compare_schema(endpoint, location, old_param.get("schema"), new_param.get("schema"), "request", frozenset())

    def compare_request_body(self, endpoint: _Endpoint, old_op: Mapping, new_op: Mapping) -> None:
        old_body = _resolve(self.base, old_op.get("requestBody"))[0]
        new_body = _resolve(self.candidate, new_op.get("requestBody"))[0]
        location = "requestBody"
        if not isinstance(old_body, Mapping) and not isinstance(new_body, Mapping):
            return
        if not isinstance(new_body, Mapping):
            self.add(endpoint, location, "request_body_removed", True, "requestBody was removed")
        elif not isinstance(old_body, Mapping):
            required = bool(new_body.get("required"))
            state = "required" if required else "optional"
            self.add(endpoint, location, "request_body_added", required, f"requestBody was added as {state}")
        else:
            if new_body.get("required") and not old_body.get("required"):
                self.add(endpoint, location, "request_body_required", True, "requestBody is now required")
            self.compare_content(endpoint, location, old_body, new_body, "request")

    def compare_responses(self, endpoint: _Endpoint, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = {str(code): value for code, value in _mapping(old_op.get("responses")).items()}
        new_responses = {str(code): value for code, value in _mapping(new_op.get("responses")).items()}
        for code in sorted(set(old_responses) | set(new_responses)):
            location = f"responses[{code}]"
            if code not in new_responses:
                self.add(endpoint, location, "response_removed", True, f"response {code} was removed")
            elif code not in old_responses:
                self.add(endpoint, location, "response_added", False, f"response {code} was added")
            else:
                old_response = _mapping(_resolve(self.base, old_responses[code])[0])
                new_response = _mapping(_resolve(self.candidate, new_responses[code])[0])
                self.compare_content(endpoint, location, old_response, new_response, "response")

    def compare_content(self, endpoint: _Endpoint, location: str, old: Mapping, new: Mapping, direction: str) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media in sorted(set(old_content) | set(new_content)):
            media_location = f"{location}[{media}]"
            if media not in new_content:
                self.add(endpoint, media_location, "media_type_removed", True, f"{media_location} was removed")
            elif media not in old_content:
                self.add(endpoint, media_location, "media_type_added", False, f"{media_location} was added")
            else:
                self.compare_schema(
                    endpoint, media_location,
                    _mapping(old_content[media]).get("schema"), _mapping(new_content[media]).get("schema"),
                    direction, frozenset(),
                )

    def compare_schema(
        self, endpoint: _Endpoint, location: str, old: object, new: object, direction: str,
        visiting: frozenset[tuple[str, str]],
    ) -> None:
        old, old_ref = _resolve(self.base, old)
        new, new_ref = _resolve(self.candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        if old_ref and new_ref:
            if (old_ref, new_ref) in visiting:
                return
            visiting = visiting | {(old_ref, new_ref)}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and _canonical(old_type) != _canonical(new_type):
            self.add(endpoint, location, "type_changed", True, f"{location} type changed from {old_type} to {new_type}")

        self.compare_enum(endpoint, location, old.get("enum"), new.get("enum"))
        self.compare_properties(endpoint, location, old, new, direction, visiting)
        if "items" in old and "items" in new:
            self.compare_schema(endpoint, f"{location}[]", old["items"], new["items"], direction, visiting)

    def compare_enum(self, endpoint: _Endpoint, location: str, old_enum: object, new_enum: object) -> None:
        if old_enum is None and new_enum is None:
            return
        if new_enum is None:
            self.add(endpoint, location, "enum_widened", False, f"{location} is no longer restricted to an enum")
            return
        if old_enum is None:
            self.add(endpoint, location, "enum_narrowed", True, f"{location} is now restricted to an enum")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            dropped = ", ".join(sorted(old_values - new_values))
            self.add(endpoint, location, "enum_narrowed", True, f"{location} enum dropped {dropped}")
        if new_values - old_values:
            added = ", ".join(sorted(new_values - old_values))
            self.add(endpoint, location, "enum_widened", False, f"{location} enum added {added}")

    def compare_properties(
        self, endpoint: _Endpoint, location: str, old: Mapping, new: Mapping, direction: str,
        visiting: frozenset[tuple[str, str]],
    ) -> None:
        old_properties, new_properties = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        is_request = direction == "request"
        prefix = "request_field" if is_request else "response_property"

        for name in sorted(set(old_properties) | set(new_properties)):
            field = f"{location}.{name}"
            if name not in new_properties:
                self.add(endpoint, field, f"{prefix}_removed", True, f"{field} was removed")
            elif name not in old_properties:
                required = name in new_required
                state = "required" if required else "optional"
                self.add(endpoint, field, f"{prefix}_added", is_request and required, f"{field} was added as {state}")
            else:
                if is_request and name in new_required and name not in old_required:
                    self.add(endpoint, field, "request_field_required", True, f"{field} is now required")
                elif is_request and name in old_required and name not in new_required:
                    self.add(endpoint, field, "request_field_optional", False, f"{field} is no longer required")
                self.compare_schema(endpoint, field, old_properties[name], new_properties[name], direction, visiting)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and classify every change.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed OpenAPI 3.x document, as a dict.

    Returns:
        A report whose ``changes`` are sorted by URL path, method, location
        and kind, and whose ``has_breaking_changes`` is ``True`` when any
        change would break existing clients.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a local ``$ref`` cannot be resolved.
    """
    for label, spec in (("base", base), ("candidate", candidate)):
        if not isinstance(spec, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(spec).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes)))
