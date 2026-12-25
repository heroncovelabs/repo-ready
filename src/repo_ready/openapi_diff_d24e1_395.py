"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
spec (already parsed into dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`ApiChange` per difference plus a ``has_breaking_changes``
gate verdict.

Only a subset of OpenAPI is compared:

* operations: every ``(path, method)`` pair under ``paths``;
* parameters: keyed by ``(in, name)``, merging path-level and operation-level
  lists, with their ``required`` flag and ``schema``;
* request bodies: the ``required`` flag, media types and their ``schema``;
* responses: status codes, media types and their ``schema``.

Schemas are compared through ``properties`` (recursively), ``items``,
``required``, ``type`` and ``enum``.  Local ``$ref`` pointers such as
``#/components/schemas/Pet`` are resolved; other references are compared as
opaque values.

Breaking rules depend on the direction data flows.  Clients *send* parameters
and request bodies, so a request schema breaks when it accepts less: a removed
or newly required field, a changed type or a narrowed enum.  Clients *read*
responses, so a response schema breaks when it guarantees less: a removed or
no-longer-required property, a changed type or a widened enum.  Removed
operations, parameters, media types and status codes are always breaking;
additions are non-breaking unless they are required inputs.

Changes are sorted by path, method, location and kind, so the report depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiffReport", "diff_openapi"]

#: Operation keys recognised under a path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate specs.

    ``location`` is a slash-separated position inside the operation such as
    ``requestBody/application/json/properties/name``; it is empty for changes
    to the operation itself.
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


def _join(*parts: str) -> str:
    return "/".join(part for part in parts if part)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        where = f"{self.method.upper()} {self.path}"
        if location:
            where += f" {location}"
        self.changes.append(ApiChange(self.path, self.method, location, kind, breaking, f"{where}: {message}"))

    @staticmethod
    def resolve(spec: Mapping, node: object) -> Mapping:
        """Follow local ``$ref`` pointers until a concrete object is reached."""
        seen: set[str] = set()
        while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
            ref = node["$ref"]
            if not ref.startswith("#/") or ref in seen:
                break
            seen.add(ref)
            target: object = spec
            for token in ref[2:].split("/"):
                target = _mapping(target).get(token.replace("~1", "/").replace("~0", "~"))
            if target is None:
                break
            node = target
        return _mapping(node)

    def compare(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            base_item = self.resolve(self.base, base_paths.get(path))
            candidate_item = self.resolve(self.candidate, candidate_paths.get(path))
            for method in HTTP_METHODS:
                base_op = base_item.get(method)
                candidate_op = candidate_item.get(method)
                if base_op is None and candidate_op is None:
                    continue
                self.path, self.method = path, method
                if candidate_op is None:
                    self.add("", "operation_removed", True, "operation was removed")
                elif base_op is None:
                    self.add("", "operation_added", False, "operation was added")
                else:
                    self.compare_operation(base_item, _mapping(base_op), candidate_item, _mapping(candidate_op))

    def compare_operation(
        self, base_item: Mapping, base_op: Mapping, candidate_item: Mapping, candidate_op: Mapping
    ) -> None:
        self.compare_parameters(
            self.parameters(self.base, base_item, base_op),
            self.parameters(self.candidate, candidate_item, candidate_op),
        )
        self.compare_request_body(
            self.resolve(self.base, base_op.get("requestBody")),
            self.resolve(self.candidate, candidate_op.get("requestBody")),
        )
        self.compare_responses(_mapping(base_op.get("responses")), _mapping(candidate_op.get("responses")))

    def parameters(self, spec: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Return the operation's effective parameters keyed by ``(in, name)``."""
        merged: dict[tuple[str, str], Mapping] = {}
        for source in (item.get("parameters"), operation.get("parameters")):
            for raw in source or ():
                parameter = self.resolve(spec, raw)
                if "name" in parameter:
                    merged[(str(parameter.get("in", "")), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(
        self, base: dict[tuple[str, str], Mapping], candidate: dict[tuple[str, str], Mapping]
    ) -> None:
        for key in sorted(set(base) | set(candidate)):
            location = _join("parameters", *key)
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in candidate:
                self.add(location, "parameter_removed", True, f"{label} was removed")
                continue
            new_required = candidate[key].get("required") is True
            if key not in base:
                state = "required" if new_required else "optional"
                self.add(location, "parameter_added", new_required, f"{state} {label} was added")
                continue
            old_required = base[key].get("required") is True
            if new_required and not old_required:
                self.add(location, "parameter_required", True, f"{label} is now required")
            elif old_required and not new_required:
                self.add(location, "parameter_optional", False, f"{label} is no longer required")
            self.compare_schema(
                base[key].get("schema"), candidate[key].get("schema"), _join(location, "schema"), _REQUEST
            )

    def compare_request_body(self, base: Mapping, candidate: Mapping) -> None:
        if not base and not candidate:
            return
        new_required = candidate.get("required") is True
        if not candidate:
            self.add("requestBody", "request_body_removed", True, "request body was removed")
            return
        if not base:
            state = "required" if new_required else "optional"
            self.add("requestBody", "request_body_added", new_required, f"{state} request body was added")
            return
        old_required = base.get("required") is True
        if new_required and not old_required:
            self.add("requestBody", "request_body_required", True, "request body is now required")
        elif old_required and not new_required:
            self.add("requestBody", "request_body_optional", False, "request body is no longer required")
        self.compare_content(base, candidate, "requestBody", _REQUEST)

    def compare_responses(self, base: Mapping, candidate: Mapping) -> None:
        # YAML loaders may parse status codes as integers.
        base = {str(status): response for status, response in base.items()}
        candidate = {str(status): response for status, response in candidate.items()}
        for status in sorted(set(base) | set(candidate)):
            location = _join("responses", status)
            old, new = base.get(status), candidate.get(status)
            if new is None:
                self.add(location, "response_removed", True, f"response {status} was removed")
            elif old is None:
                self.add(location, "response_added", False, f"response {status} was added")
            else:
                self.compare_content(
                    self.resolve(self.base, old), self.resolve(self.candidate, new), location, _RESPONSE
                )

    def compare_content(self, base: Mapping, candidate: Mapping, location: str, direction: str) -> None:
        base_content = _mapping(base.get("content"))
        candidate_content = _mapping(candidate.get("content"))
        for media_type in sorted(set(base_content) | set(candidate_content)):
            media_location = _join(location, media_type)
            if media_type not in candidate_content:
                self.add(media_location, "media_type_removed", True, f"media type {media_type} was removed")
            elif media_type not in base_content:
                self.add(media_location, "media_type_added", False, f"media type {media_type} was added")
            else:
                self.compare_schema(
                    _mapping(base_content[media_type]).get("schema"),
                    _mapping(candidate_content[media_type]).get("schema"),
                    media_location,
                    direction,
                )

    def compare_schema(
        self,
        base_raw: object,
        candidate_raw: object,
        location: str,
        direction: str,
        seen: frozenset[tuple[str, str]] = frozenset(),
    ) -> None:
        refs = (_mapping(base_raw).get("$ref"), _mapping(candidate_raw).get("$ref"))
        if all(isinstance(ref, str) for ref in refs):
            if refs in seen:
                return
            seen = seen | {refs}
        base = self.resolve(self.base, base_raw)
        candidate = self.resolve(self.candidate, candidate_raw)
        is_request = direction == _REQUEST

        if "type" in base and "type" in candidate and base["type"] != candidate["type"]:
            self.add(
                location, "type_changed", True, f"type changed from {base['type']!r} to {candidate['type']!r}"
            )

        self.compare_enum(base.get("enum"), candidate.get("enum"), location, is_request)

        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        for name in sorted(set(base_properties) | set(candidate_properties)):
            property_location = _join(location, "properties", name)
            if name not in candidate_properties:
                self.add(property_location, "property_removed", True, f"{direction} property {name!r} was removed")
                continue
            new_required = name in candidate_required
            if name not in base_properties:
                state = "required" if new_required else "optional"
                self.add(
                    property_location, "property_added", is_request and new_required,
                    f"{state} {direction} property {name!r} was added",
                )
                continue
            old_required = name in base_required
            if new_required and not old_required:
                self.add(
                    property_location, "required_added", is_request,
                    f"{direction} property {name!r} is now required",
                )
            elif old_required and not new_required:
                self.add(
                    property_location, "required_removed", not is_request,
                    f"{direction} property {name!r} is no longer required",
                )
            self.compare_schema(
                base_properties[name], candidate_properties[name], property_location, direction, seen
            )

        if "items" in base and "items" in candidate:
            self.compare_schema(base["items"], candidate["items"], _join(location, "items"), direction, seen)

    def compare_enum(self, base: object, candidate: object, location: str, is_request: bool) -> None:
        if base is None and candidate is None:
            return
        old_values = None if base is None else {_canonical(value) for value in base}
        new_values = None if candidate is None else {_canonical(value) for value in candidate}
        if old_values == new_values:
            return
        # A missing enum accepts every value.
        if new_values is not None and (old_values is None or old_values - new_values):
            dropped = "" if old_values is None else f": dropped {', '.join(sorted(old_values - new_values))}"
            self.add(location, "enum_narrowed", is_request, f"enum was narrowed{dropped}")
        if old_values is not None and (new_values is None or new_values - old_values):
            added = "" if new_values is None else f": added {', '.join(sorted(new_values - old_values))}"
            self.add(location, "enum_widened", not is_request, f"enum was widened{added}")


def _sort_key(change: ApiChange) -> tuple:
    method_order = HTTP_METHODS.index(change.method) if change.method in HTTP_METHODS else len(HTTP_METHODS)
    return (change.path, method_order, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and classify every change.

    Args:
        base: The currently published OpenAPI 3.x document as a dict.
        candidate: The proposed OpenAPI 3.x document as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is ``True`` when any change
        may break existing clients.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, spec in (("base", base), ("candidate", candidate)):
        if not isinstance(spec, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(spec).__name__}")
    differ = _Differ(base, candidate)
    differ.compare()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
