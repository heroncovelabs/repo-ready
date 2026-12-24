"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
OpenAPI document (as dicts) and returns an :class:`OpenApiDiff` holding one
:class:`OpenApiChange` per difference plus a ``has_breaking_changes`` verdict
suitable for a CI gate.

The subset compared, and how each change is classified:

Endpoints
    ``endpoint_removed`` (breaking) / ``endpoint_added``: an HTTP method under
    a path disappeared or appeared.  A removed path reports every operation.
Parameters (keyed by ``in`` and ``name``; path-level and operation-level
parameters are merged, the operation winning)
    ``parameter_added_required`` (breaking) / ``parameter_added_optional``,
    ``parameter_became_required`` (breaking) / ``parameter_became_optional``,
    ``parameter_removed`` (breaking).
Request body
    ``request_body_became_required`` (breaking) /
    ``request_body_became_optional``, ``media_type_removed`` (breaking) /
    ``media_type_added``, plus a schema walk in the request direction.
Responses
    ``response_removed`` (breaking) / ``response_added`` per status code,
    ``media_type_removed`` (breaking) / ``media_type_added``, plus a schema
    walk in the response direction.
Schemas (recursing into ``properties`` and ``items``; local
``#/components/...`` ``$ref`` values are resolved)
    ``property_removed`` (breaking in both directions),
    ``property_added_required`` (breaking in requests) /
    ``property_added_optional``, ``property_became_required`` (breaking in
    requests), ``property_became_optional`` (breaking in responses),
    ``type_changed`` (breaking), ``enum_narrowed`` (breaking),
    ``enum_widened`` (breaking in responses, where clients may meet values
    they do not know).

Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "OpenApiChange", "OpenApiDiff", "diff_openapi"]

#: Operation keys recognised under a path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and candidate documents.

    ``path`` and ``method`` name the operation (``method`` is upper case and
    empty only if no operation applies).  ``location`` pinpoints the change
    inside the operation, such as ``request.body.application/json#/properties/name``
    or ``parameters.query.limit``.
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

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _pointer(location: str, *tokens: str) -> str:
    for token in tokens:
        location += "/" + token.replace("~", "~0").replace("/", "~1")
    return location


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(OpenApiChange(self.path, self.method, location, kind, breaking, message))

    def resolve(self, document: Mapping, schema: object, seen: frozenset[str]) -> tuple[Mapping, frozenset[str]]:
        """Follow local ``$ref`` chains, returning ``{}`` for unknown or cyclic refs."""
        schema = _mapping(schema)
        while isinstance(schema.get("$ref"), str):
            ref = schema["$ref"]
            if not ref.startswith("#/") or ref in seen:
                return {}, seen
            seen = seen | {ref}
            target: object = document
            for token in ref[2:].split("/"):
                target = _mapping(target).get(token.replace("~1", "/").replace("~0", "~"))
            schema = _mapping(target)
        return schema, seen

    def compare_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            self.path = path
            base_item = _mapping(base_paths.get(path))
            candidate_item = _mapping(candidate_paths.get(path))
            for method in HTTP_METHODS:
                self.method = method.upper()
                if method in base_item and method not in candidate_item:
                    self.add("", "endpoint_removed", True, f"{self.method} {path} was removed")
                elif method not in base_item and method in candidate_item:
                    self.add("", "endpoint_added", False, f"{self.method} {path} was added")
                elif method in base_item:
                    self.compare_operation(base_item, candidate_item, method)

    def compare_operation(self, base_item: Mapping, candidate_item: Mapping, method: str) -> None:
        base_operation = _mapping(base_item[method])
        candidate_operation = _mapping(candidate_item[method])
        self.compare_parameters(
            self.parameters(self.base, base_item, base_operation),
            self.parameters(self.candidate, candidate_item, candidate_operation),
        )
        self.compare_request_body(base_operation.get("requestBody"), candidate_operation.get("requestBody"))
        self.compare_responses(_mapping(base_operation.get("responses")), _mapping(candidate_operation.get("responses")))

    def parameters(self, document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        merged: dict[tuple[str, str], Mapping] = {}
        for source in (item.get("parameters"), operation.get("parameters")):
            for raw in source if isinstance(source, list) else ():
                parameter, _ = self.resolve(document, raw, frozenset())
                if "name" in parameter:
                    merged[(str(parameter.get("in", "")), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(self, base: dict[tuple[str, str], Mapping], candidate: dict[tuple[str, str], Mapping]) -> None:
        for key in sorted(set(base) | set(candidate)):
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in candidate:
                self.add(location, "parameter_removed", True, f"{label} was removed")
                continue
            required = candidate[key].get("required") is True or key[0] == "path"
            if key not in base:
                if required:
                    self.add(location, "parameter_added_required", True, f"required {label} was added")
                else:
                    self.add(location, "parameter_added_optional", False, f"optional {label} was added")
                continue
            was_required = base[key].get("required") is True or key[0] == "path"
            if required and not was_required:
                self.add(location, "parameter_became_required", True, f"{label} is now required")
            elif was_required and not required:
                self.add(location, "parameter_became_optional", False, f"{label} is no longer required")
            self.compare_schema(
                base[key].get("schema"), candidate[key].get("schema"), location + "#", _REQUEST,
                frozenset(), frozenset(),
            )

    def compare_request_body(self, base_raw: object, candidate_raw: object) -> None:
        base_body, _ = self.resolve(self.base, base_raw, frozenset())
        candidate_body, _ = self.resolve(self.candidate, candidate_raw, frozenset())
        required = candidate_body.get("required") is True
        was_required = base_body.get("required") is True
        if required and not was_required:
            self.add("request.body", "request_body_became_required", True, "request body is now required")
        elif was_required and not required:
            self.add("request.body", "request_body_became_optional", False, "request body is no longer required")
        self.compare_content(base_body, candidate_body, "request.body", _REQUEST)

    def compare_responses(self, base: Mapping, candidate: Mapping) -> None:
        for status in sorted(set(map(str, base)) | set(map(str, candidate))):
            location = f"responses.{status}"
            base_response = base.get(status, base.get(int(status)) if status.isdigit() else None)
            candidate_response = candidate.get(status, candidate.get(int(status)) if status.isdigit() else None)
            if candidate_response is None:
                self.add(location, "response_removed", True, f"response {status} was removed")
            elif base_response is None:
                self.add(location, "response_added", False, f"response {status} was added")
            else:
                self.compare_content(
                    self.resolve(self.base, base_response, frozenset())[0],
                    self.resolve(self.candidate, candidate_response, frozenset())[0],
                    location, _RESPONSE,
                )

    def compare_content(self, base: Mapping, candidate: Mapping, location: str, direction: str) -> None:
        base_content = _mapping(base.get("content"))
        candidate_content = _mapping(candidate.get("content"))
        for media_type in sorted(set(base_content) | set(candidate_content)):
            media_location = f"{location}.{media_type}"
            if media_type not in candidate_content:
                self.add(media_location, "media_type_removed", True, f"{direction} media type {media_type} was removed")
            elif media_type not in base_content:
                self.add(media_location, "media_type_added", False, f"{direction} media type {media_type} was added")
            else:
                self.compare_schema(
                    _mapping(base_content[media_type]).get("schema"),
                    _mapping(candidate_content[media_type]).get("schema"),
                    media_location + "#", direction, frozenset(), frozenset(),
                )

    def compare_schema(
        self, base_raw: object, candidate_raw: object, location: str, direction: str,
        base_seen: frozenset[str], candidate_seen: frozenset[str],
    ) -> None:
        base, base_seen = self.resolve(self.base, base_raw, base_seen)
        candidate, candidate_seen = self.resolve(self.candidate, candidate_raw, candidate_seen)
        if "type" in base and base.get("type") != candidate.get("type"):
            self.add(
                location, "type_changed", True,
                f"{direction} schema type changed from {base.get('type')!r} to {candidate.get('type')!r}",
            )
        self.compare_enum(base, candidate, location, direction)
        self.compare_properties(base, candidate, location, direction, base_seen, candidate_seen)
        if "items" in base and "items" in candidate:
            self.compare_schema(
                base["items"], candidate["items"], _pointer(location, "items"), direction, base_seen, candidate_seen
            )

    def compare_enum(self, base: Mapping, candidate: Mapping, location: str, direction: str) -> None:
        base_enum, candidate_enum = base.get("enum"), candidate.get("enum")
        if not isinstance(candidate_enum, list):
            if isinstance(base_enum, list):
                self.add(location, "enum_widened", direction == _RESPONSE, f"{direction} enum restriction was removed")
            return
        if not isinstance(base_enum, list):
            self.add(location, "enum_narrowed", True, f"{direction} values are now restricted to an enum")
            return
        base_values = {_canonical(value) for value in base_enum}
        candidate_values = {_canonical(value) for value in candidate_enum}
        if base_values - candidate_values:
            dropped = ", ".join(sorted(base_values - candidate_values))
            self.add(location, "enum_narrowed", True, f"{direction} enum dropped {dropped}")
        if candidate_values - base_values:
            added = ", ".join(sorted(candidate_values - base_values))
            self.add(location, "enum_widened", direction == _RESPONSE, f"{direction} enum added {added}")

    def compare_properties(
        self, base: Mapping, candidate: Mapping, location: str, direction: str,
        base_seen: frozenset[str], candidate_seen: frozenset[str],
    ) -> None:
        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        is_request = direction == _REQUEST
        for name in sorted(set(base_properties) | set(candidate_properties)):
            property_location = _pointer(location, "properties", name)
            label = f"{direction} property {property_location}"
            if name not in candidate_properties:
                self.add(property_location, "property_removed", True, f"{label} was removed")
            elif name not in base_properties:
                if name in candidate_required:
                    self.add(property_location, "property_added_required", is_request, f"required {label} was added")
                else:
                    self.add(property_location, "property_added_optional", False, f"optional {label} was added")
            else:
                if name in candidate_required and name not in base_required:
                    self.add(property_location, "property_became_required", is_request, f"{label} is now required")
                elif name in base_required and name not in candidate_required:
                    self.add(
                        property_location, "property_became_optional", not is_request, f"{label} is no longer required"
                    )
                self.compare_schema(
                    base_properties[name], candidate_properties[name], property_location, direction,
                    base_seen, candidate_seen,
                )


def _sort_key(change: OpenApiChange) -> tuple[str, str, str, str]:
    return (change.path, change.method, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare the ``base`` OpenAPI document with ``candidate``.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed document, as a dict.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted by path, method,
        location and kind and whose ``has_breaking_changes`` is ``True`` when
        any change may break existing clients.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
