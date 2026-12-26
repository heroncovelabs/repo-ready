"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
document (already parsed into dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`ChangeRecord` per change plus a ``has_breaking_changes``
gate verdict.

The supported subset is ``paths``, the HTTP methods under each path,
``parameters`` (path-level and operation-level, keyed by ``in`` and
``name``), ``requestBody`` and ``responses``.  Media-type schemas are compared
recursively through ``properties`` and ``items``.  Local ``$ref`` pointers
such as ``#/components/schemas/Pet`` are resolved; other references are
compared as opaque values.

A change is *breaking* when a client written against the base document may
stop working against the candidate:

``endpoint_removed`` (breaking) / ``endpoint_added``
    A path, or an HTTP method under a kept path, is gone or new.
``parameter_added``
    Breaking when the new parameter is required.
``parameter_removed``
    Not breaking: the server simply ignores what clients still send.
``parameter_became_required`` (breaking) / ``parameter_became_optional``
``request_body_added``
    Breaking when the new body is required.
``request_body_removed``
    Not breaking.
``request_body_became_required`` (breaking) / ``request_body_became_optional``
``response_removed`` (breaking) / ``response_added``
    A response status code is gone or new.
``media_type_removed`` (breaking) / ``media_type_added``
``property_added``
    Breaking only for a new *required* request property.
``property_removed``
    Breaking in responses, where clients may read the property.
``property_became_required`` / ``property_became_optional``
    Breaking for request schemas when a property becomes required, and for
    response schemas when a property may now be absent.
``type_changed`` (breaking)
``enum_narrowed`` / ``enum_widened``
    Narrowing is breaking for request values (parameters and bodies);
    widening is breaking for response values, which clients may not handle.

Records are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["ChangeRecord", "HTTP_METHODS", "OpenApiDiffReport", "diff_openapi"]

#: Operation keys of an OpenAPI path item, in reporting order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ChangeRecord:
    """One change between two OpenAPI documents.

    ``path`` and ``method`` identify the operation (``method`` is upper case).
    ``location`` is a ``/``-joined pointer inside the operation such as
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
    """The sorted change records of :func:`diff_openapi`."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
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


def _join(*segments: str) -> str:
    return "/".join(segment for segment in segments if segment)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []
        self._path = ""
        self._method = ""

    def add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(ChangeRecord(self._path, self._method, location, kind, breaking, message))

    @staticmethod
    def resolve(document: Mapping, node: object) -> object:
        """Follow local ``$ref`` pointers until a non-reference node is reached."""
        seen: set[str] = set()
        while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
            ref = node["$ref"]
            if not ref.startswith("#/") or ref in seen:
                return node
            seen.add(ref)
            target: object = document
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(target, Mapping) or token not in target:
                    return node
                target = target[token]
            node = target
        return node

    def compare_paths(self) -> None:
        base_paths = self.base.get("paths") or {}
        candidate_paths = self.candidate.get("paths") or {}
        for path in sorted(set(base_paths) | set(candidate_paths)):
            old_item = base_paths.get(path) or {}
            new_item = candidate_paths.get(path) or {}
            for method in HTTP_METHODS:
                self._path, self._method = path, method.upper()
                old_op, new_op = old_item.get(method), new_item.get(method)
                if old_op is None and new_op is None:
                    continue
                if new_op is None:
                    self.add("", "endpoint_removed", True, f"{method.upper()} {path} was removed")
                elif old_op is None:
                    self.add("", "endpoint_added", False, f"{method.upper()} {path} was added")
                else:
                    self.compare_parameters(old_item, old_op, new_item, new_op)
                    self.compare_request_body(old_op.get("requestBody"), new_op.get("requestBody"))
                    self.compare_responses(old_op.get("responses") or {}, new_op.get("responses") or {})

    def parameters(self, document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in [*(item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter = self.resolve(document, raw)
            if isinstance(parameter, Mapping) and "name" in parameter:
                merged[(str(parameter.get("in", "")), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(self, old_item: Mapping, old_op: Mapping, new_item: Mapping, new_op: Mapping) -> None:
        old_params = self.parameters(self.base, old_item, old_op)
        new_params = self.parameters(self.candidate, new_item, new_op)
        for key in sorted(set(old_params) | set(new_params)):
            location = _join("parameters", *key)
            label = f"{key[0]} parameter {key[1]!r}"
            old, new = old_params.get(key), new_params.get(key)
            if new is None:
                self.add(location, "parameter_removed", False, f"{label} was removed")
                continue
            new_required = bool(new.get("required"))
            if old is None:
                state = "required" if new_required else "optional"
                self.add(location, "parameter_added", new_required, f"new {state} {label}")
                continue
            old_required = bool(old.get("required"))
            if new_required and not old_required:
                self.add(location, "parameter_became_required", True, f"{label} is now required")
            elif old_required and not new_required:
                self.add(location, "parameter_became_optional", False, f"{label} is no longer required")
            self.compare_schema(old.get("schema"), new.get("schema"), location, _REQUEST)

    def compare_request_body(self, old_raw: object, new_raw: object) -> None:
        old = self.resolve(self.base, old_raw)
        new = self.resolve(self.candidate, new_raw)
        if old is None and new is None:
            return
        if new is None:
            self.add("requestBody", "request_body_removed", False, "request body was removed")
            return
        new_required = bool(new.get("required"))
        if old is None:
            state = "required" if new_required else "optional"
            self.add("requestBody", "request_body_added", new_required, f"new {state} request body")
            return
        old_required = bool(old.get("required"))
        if new_required and not old_required:
            self.add("requestBody", "request_body_became_required", True, "request body is now required")
        elif old_required and not new_required:
            self.add("requestBody", "request_body_became_optional", False, "request body is no longer required")
        self.compare_content(old, new, "requestBody", _REQUEST)

    def compare_responses(self, old_responses: Mapping, new_responses: Mapping) -> None:
        # Status codes may be parsed as int keys (e.g. from YAML), so compare them as strings.
        old_responses = {str(status): response for status, response in old_responses.items()}
        new_responses = {str(status): response for status, response in new_responses.items()}
        for status in sorted(set(old_responses) | set(new_responses)):
            location = _join("responses", status)
            old = self.resolve(self.base, old_responses.get(status))
            new = self.resolve(self.candidate, new_responses.get(status))
            if new is None:
                self.add(location, "response_removed", True, f"response {status} was removed")
            elif old is None:
                self.add(location, "response_added", False, f"response {status} was added")
            else:
                self.compare_content(old, new, location, _RESPONSE)

    def compare_content(self, old: Mapping, new: Mapping, location: str, direction: str) -> None:
        old_content = old.get("content") or {}
        new_content = new.get("content") or {}
        for media_type in sorted(set(old_content) | set(new_content)):
            media_location = _join(location, media_type)
            if media_type not in new_content:
                self.add(media_location, "media_type_removed", True, f"media type {media_type} was removed")
            elif media_type not in old_content:
                self.add(media_location, "media_type_added", False, f"media type {media_type} was added")
            else:
                self.compare_schema(
                    (old_content[media_type] or {}).get("schema"),
                    (new_content[media_type] or {}).get("schema"),
                    media_location,
                    direction,
                )

    def compare_schema(
        self, old_raw: object, new_raw: object, location: str, direction: str, active: frozenset = frozenset()
    ) -> None:
        old = self.resolve(self.base, old_raw)
        new = self.resolve(self.candidate, new_raw)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        pair = (id(old), id(new))
        if pair in active:
            return
        active = active | {pair}

        if old.get("type") != new.get("type"):
            self.add(
                location, "type_changed", True,
                f"{location} type changed from {old.get('type')!r} to {new.get('type')!r}",
            )
        self.compare_enum(old.get("enum"), new.get("enum"), location, direction)
        self.compare_properties(old, new, location, direction, active)
        if "items" in old and "items" in new:
            self.compare_schema(old["items"], new["items"], _join(location, "items"), direction, active)

    def compare_enum(self, old_enum: object, new_enum: object, location: str, direction: str) -> None:
        if old_enum is None and new_enum is None:
            return
        narrowed_breaking = direction == _REQUEST
        # A missing enum accepts every value.
        if old_enum is None:
            self.add(location, "enum_narrowed", narrowed_breaking, f"{location} is now restricted to an enum")
            return
        if new_enum is None:
            self.add(location, "enum_widened", not narrowed_breaking, f"{location} is no longer restricted to an enum")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            dropped = ", ".join(sorted(old_values - new_values))
            self.add(location, "enum_narrowed", narrowed_breaking, f"{location} enum dropped {dropped}")
        if new_values - old_values:
            added = ", ".join(sorted(new_values - old_values))
            self.add(location, "enum_widened", not narrowed_breaking, f"{location} enum added {added}")

    def compare_properties(
        self, old: Mapping, new: Mapping, location: str, direction: str, active: frozenset
    ) -> None:
        old_properties = old.get("properties") or {}
        new_properties = new.get("properties") or {}
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        request = direction == _REQUEST

        for name in sorted(set(old_properties) | set(new_properties)):
            property_location = _join(location, "properties", name)
            if name not in new_properties:
                self.add(
                    property_location, "property_removed", not request,
                    f"{direction} property {property_location} was removed",
                )
            elif name not in old_properties:
                required = name in new_required
                state = "required" if required else "optional"
                self.add(
                    property_location, "property_added", request and required,
                    f"new {state} {direction} property {property_location}",
                )
            else:
                if name in new_required and name not in old_required:
                    self.add(
                        property_location, "property_became_required", request,
                        f"{direction} property {property_location} is now required",
                    )
                elif name in old_required and name not in new_required:
                    self.add(
                        property_location, "property_became_optional", not request,
                        f"{direction} property {property_location} is no longer required",
                    )
                self.compare_schema(
                    old_properties[name], new_properties[name], property_location, direction, active
                )


def _sort_key(change: ChangeRecord) -> tuple:
    method_order = HTTP_METHODS.index(change.method.lower())
    return (change.path, method_order, change.location, change.kind, change.message)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` OpenAPI document.

    Args:
        base: The published OpenAPI 3.x document, as a dict.
        candidate: The proposed document, as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
