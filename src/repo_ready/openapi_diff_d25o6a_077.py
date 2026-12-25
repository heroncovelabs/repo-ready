"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
document (already parsed into dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`OpenApiChange` per difference and a
``has_breaking_changes`` gate verdict.

The comparison covers this subset of the specification:

* ``paths`` and their HTTP methods (operations),
* operation parameters, keyed by ``in`` and ``name``; path-level parameters
  apply to every operation unless the operation overrides them,
* ``requestBody`` media types and their schemas,
* ``responses`` status codes and their media type schemas.

Schemas are compared recursively through ``properties`` and ``items``,
looking at ``type``, ``enum`` and ``required``.  ``$ref`` is not resolved.

Change kinds and whether they break existing clients:

``path_removed`` / ``operation_removed`` (breaking)
    An endpoint is gone.  ``path_added`` / ``operation_added`` are not breaking.
``parameter_removed`` (breaking) / ``parameter_added`` (non-breaking)
    A parameter is gone, or a new optional parameter appeared.
``parameter_required_added`` (breaking) / ``parameter_required_removed`` (non-breaking)
    A parameter is new and required, or an existing one became required; or a
    required parameter became optional.
``request_body_removed`` (breaking) / ``request_body_added`` (non-breaking)
    The request body or one of its media types is gone, or appeared.  A new
    required request body is reported as ``request_body_required_added``
    (breaking).
``response_removed`` (breaking) / ``response_added`` (non-breaking)
    A response status code or one of its media types is gone, or appeared.
``property_removed`` (breaking) / ``property_added`` (non-breaking)
    A schema property is gone, or a new optional property appeared.
``required_added`` (breaking) / ``required_removed`` (non-breaking)
    A request schema property is new and required, or became required; or a
    required property became optional.  Only request schemas report these,
    since response ``required`` lists constrain the server, not the client.
``enum_narrowed`` (breaking) / ``enum_widened`` (non-breaking)
    ``enum`` lost or gained values, or was introduced or dropped.
``type_changed`` (breaking)
    ``type`` differs.

Records are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys of an OpenAPI path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_removed",
        "parameter_required_added",
        "request_body_removed",
        "request_body_required_added",
        "response_removed",
        "property_removed",
        "required_added",
        "enum_narrowed",
        "type_changed",
    }
)


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between two OpenAPI documents.

    ``path`` is the URL template (``/users/{id}``), ``method`` the upper-case
    HTTP method or ``""`` for path-level changes, and ``location`` a dotted
    position inside the operation such as ``parameters.query.limit`` or
    ``responses.200.application/json.properties.id``.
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


def _join(location: str, *parts: object) -> str:
    return ".".join([location, *map(str, parts)])


def _parameters(path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (path_item.get("parameters"), operation.get("parameters")):
        for parameter in source or ():
            if isinstance(parameter, Mapping) and "name" in parameter:
                merged[(str(parameter.get("in", "")), str(parameter["name"]))] = parameter
    return merged


def _content_schemas(holder: Mapping) -> dict[str, Mapping]:
    return {
        str(media): _mapping(_mapping(entry).get("schema"))
        for media, entry in _mapping(holder.get("content")).items()
    }


class _Differ:
    def __init__(self) -> None:
        self.changes: list[OpenApiChange] = []

    def add(self, path: str, method: str, location: str, kind: str, message: str) -> None:
        self.changes.append(OpenApiChange(path, method, location, kind, kind in BREAKING_KINDS, message))

    def compare_documents(self, base: Mapping, candidate: Mapping) -> None:
        base_paths = _mapping(base.get("paths"))
        candidate_paths = _mapping(candidate.get("paths"))
        for path in sorted(set(base_paths) - set(candidate_paths)):
            self.add(path, "", "", "path_removed", f"path {path} was removed")
        for path in sorted(set(candidate_paths) - set(base_paths)):
            self.add(path, "", "", "path_added", f"path {path} was added")
        for path in sorted(set(base_paths) & set(candidate_paths)):
            self.compare_path_item(path, _mapping(base_paths[path]), _mapping(candidate_paths[path]))

    def compare_path_item(self, path: str, base: Mapping, candidate: Mapping) -> None:
        for name in HTTP_METHODS:
            method = name.upper()
            if name in base and name not in candidate:
                self.add(path, method, "", "operation_removed", f"{method} {path} was removed")
            elif name in candidate and name not in base:
                self.add(path, method, "", "operation_added", f"{method} {path} was added")
            elif name in base:
                ctx = (path, method)
                old_op, new_op = _mapping(base[name]), _mapping(candidate[name])
                self.compare_parameters(ctx, _parameters(base, old_op), _parameters(candidate, new_op))
                self.compare_request_body(ctx, _mapping(old_op.get("requestBody")), _mapping(new_op.get("requestBody")))
                self.compare_responses(ctx, _mapping(old_op.get("responses")), _mapping(new_op.get("responses")))

    def compare_parameters(
        self, ctx: tuple[str, str], base: dict[tuple[str, str], Mapping], candidate: dict[tuple[str, str], Mapping]
    ) -> None:
        path, method = ctx
        for key in sorted(set(base) | set(candidate)):
            location = _join("parameters", *key)
            label = f"{key[0]} parameter {key[1]!r} of {method} {path}"
            if key not in candidate:
                self.add(path, method, location, "parameter_removed", f"{label} was removed")
                continue
            new_required = candidate[key].get("required") is True
            if key not in base:
                if new_required:
                    self.add(path, method, location, "parameter_required_added", f"required {label} was added")
                else:
                    self.add(path, method, location, "parameter_added", f"optional {label} was added")
                continue
            old_required = base[key].get("required") is True
            if new_required and not old_required:
                self.add(path, method, location, "parameter_required_added", f"{label} is now required")
            elif old_required and not new_required:
                self.add(path, method, location, "parameter_required_removed", f"{label} is no longer required")
            self.compare_schema(
                ctx, location, _mapping(base[key].get("schema")), _mapping(candidate[key].get("schema")), request=True
            )

    def compare_request_body(self, ctx: tuple[str, str], base: Mapping, candidate: Mapping) -> None:
        path, method = ctx
        if not base and not candidate:
            return
        if base and not candidate:
            self.add(path, method, "requestBody", "request_body_removed", f"request body of {method} {path} was removed")
            return
        new_required = candidate.get("required") is True
        if not base:
            kind, state = ("request_body_required_added", "required") if new_required else ("request_body_added", "optional")
            self.add(path, method, "requestBody", kind, f"{state} request body of {method} {path} was added")
            return
        if new_required and base.get("required") is not True:
            self.add(
                path, method, "requestBody", "request_body_required_added",
                f"request body of {method} {path} is now required",
            )
        self.compare_content(ctx, "requestBody", base, candidate, request=True)

    def compare_responses(self, ctx: tuple[str, str], base: Mapping, candidate: Mapping) -> None:
        path, method = ctx
        for status in sorted(set(map(str, base)) | set(map(str, candidate))):
            old, new = _status(base, status), _status(candidate, status)
            location = _join("responses", status)
            if new is None:
                self.add(path, method, location, "response_removed", f"{method} {path} no longer returns {status}")
            elif old is None:
                self.add(path, method, location, "response_added", f"{method} {path} now returns {status}")
            else:
                self.compare_content(ctx, location, old, new, request=False)

    def compare_content(self, ctx: tuple[str, str], location: str, base: Mapping, candidate: Mapping, *, request: bool) -> None:
        path, method = ctx
        removed_kind, added_kind = ("request_body_removed", "request_body_added") if request else (
            "response_removed", "response_added"
        )
        old_schemas, new_schemas = _content_schemas(base), _content_schemas(candidate)
        for media in sorted(set(old_schemas) | set(new_schemas)):
            media_location = _join(location, media)
            if media not in new_schemas:
                self.add(path, method, media_location, removed_kind, f"{media_location} was removed")
            elif media not in old_schemas:
                self.add(path, method, media_location, added_kind, f"{media_location} was added")
            else:
                self.compare_schema(ctx, media_location, old_schemas[media], new_schemas[media], request=request)

    def compare_schema(self, ctx: tuple[str, str], location: str, base: Mapping, candidate: Mapping, *, request: bool) -> None:
        path, method = ctx
        if base == candidate:
            return
        if base.get("type") != candidate.get("type"):
            self.add(
                path, method, location, "type_changed",
                f"{location} type changed from {base.get('type')} to {candidate.get('type')}",
            )
        self.compare_enum(ctx, location, base, candidate)
        self.compare_properties(ctx, location, base, candidate, request=request)
        old_items, new_items = base.get("items"), candidate.get("items")
        if isinstance(old_items, Mapping) and isinstance(new_items, Mapping):
            self.compare_schema(ctx, _join(location, "items"), old_items, new_items, request=request)

    def compare_enum(self, ctx: tuple[str, str], location: str, base: Mapping, candidate: Mapping) -> None:
        path, method = ctx
        old_enum, new_enum = base.get("enum"), candidate.get("enum")
        if old_enum is None and new_enum is None:
            return
        if new_enum is None:
            self.add(path, method, location, "enum_widened", f"{location} no longer restricts values to an enum")
            return
        if old_enum is None:
            self.add(path, method, location, "enum_narrowed", f"{location} is now restricted to an enum")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            dropped = ", ".join(sorted(old_values - new_values))
            self.add(path, method, location, "enum_narrowed", f"{location} enum dropped {dropped}")
        if new_values - old_values:
            added = ", ".join(sorted(new_values - old_values))
            self.add(path, method, location, "enum_widened", f"{location} enum added {added}")

    def compare_properties(
        self, ctx: tuple[str, str], location: str, base: Mapping, candidate: Mapping, *, request: bool
    ) -> None:
        path, method = ctx
        old_properties = _mapping(base.get("properties"))
        new_properties = _mapping(candidate.get("properties"))
        old_required = set(base.get("required") or ()) if request else set()
        new_required = set(candidate.get("required") or ()) if request else set()

        for name in sorted(set(old_properties) | set(new_properties)):
            property_location = _join(location, "properties", name)
            if name not in new_properties:
                self.add(path, method, property_location, "property_removed", f"{property_location} was removed")
                continue
            if name not in old_properties:
                if name in new_required:
                    self.add(path, method, property_location, "required_added", f"required {property_location} was added")
                else:
                    self.add(path, method, property_location, "property_added", f"optional {property_location} was added")
                continue
            if name in new_required and name not in old_required:
                self.add(path, method, property_location, "required_added", f"{property_location} is now required")
            elif name in old_required and name not in new_required:
                self.add(path, method, property_location, "required_removed", f"{property_location} is no longer required")
            self.compare_schema(
                ctx, property_location, _mapping(old_properties[name]), _mapping(new_properties[name]), request=request
            )


def _status(responses: Mapping, status: str) -> Mapping | None:
    # YAML loaders may parse status codes as integers.
    for key, value in responses.items():
        if str(key) == status:
            return _mapping(value)
    return None


def _sort_key(change: OpenApiChange) -> tuple[str, str, str, str]:
    return (change.path, change.method, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed OpenAPI 3.x document, as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ()
    differ.compare_documents(base, candidate)
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
