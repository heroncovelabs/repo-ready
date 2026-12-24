"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
document side by side and returns an :class:`OpenApiDiffReport` holding one
:class:`ApiChange` per difference and a ``has_breaking_changes`` verdict.

The supported subset is ``paths``, the HTTP operations under each path,
their ``parameters`` (path-level ones are merged in, operation-level ones
override them), JSON-like ``requestBody`` schemas and ``responses`` status
codes with their schemas.  Local ``$ref`` pointers such as
``#/components/schemas/Pet`` are resolved; other references are compared
verbatim.

A change is *breaking* when a client written against the base document may
stop working against the candidate:

* removed paths, operations, parameters, response status codes, media types
  and request/response properties;
* a parameter, request body or request property that is new and required,
  or that became required;
* a response property that is no longer required (it may now be absent);
* a ``type`` change anywhere, and any ``enum`` that lost values;
* an ``enum`` that gained values in a response (clients may not handle it).

Additions that clients can ignore, such as optional parameters, optional
request properties, new response properties, new status codes or new
operations, are non-breaking.  Schemas are compared recursively through
``properties`` and ``items``.

Each change has an ``endpoint`` (``"GET /pets"``, or just the path for
path-level changes) and a dotted ``location`` inside it such as
``requestBody.application/json.owner.name`` or
``responses.200.application/json.[].id`` (``[]`` stands for array items).
Changes are sorted by endpoint, location and kind, so the result depends only
on the documents' contents.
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

#: Operation keys recognised under a path item, in reporting order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents."""

    kind: str
    endpoint: str
    location: str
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


def _check_document(document: object, label: str) -> Mapping:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    version = document.get("openapi")
    if version is not None and not str(version).startswith("3."):
        raise ValueError(f"{label} is not an OpenAPI 3.x document (openapi: {version!r})")
    return document


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _join(location: str, token: str) -> str:
    return f"{location}.{token}" if location else token


def _resolve(document: Mapping, schema: Mapping) -> tuple[Mapping, str | None]:
    """Follow a local ``$ref``; return the target and the reference followed."""
    ref = schema.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return schema, None
    target: object = document
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(target, Mapping) or token not in target:
            return schema, None
        target = target[token]
    return _mapping(target), ref


def _parameters(path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (path_item.get("parameters") or (), operation.get("parameters") or ()):
        for parameter in source:
            if isinstance(parameter, Mapping) and "name" in parameter:
                merged[(str(parameter.get("in", "query")), str(parameter["name"]))] = parameter
    return merged


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, kind: str, endpoint: str, location: str, breaking: bool, message: str) -> None:
        self.changes.append(ApiChange(kind, endpoint, location, breaking, message))

    def compare_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) - set(new_paths)):
            self.add("path_removed", path, "", True, f"path {path} was removed")
        for path in sorted(set(new_paths) - set(old_paths)):
            self.add("path_added", path, "", False, f"path {path} was added")
        for path in sorted(set(old_paths) & set(new_paths)):
            self.compare_path_item(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def compare_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            endpoint = f"{method.upper()} {path}"
            in_old, in_new = method in old_item, method in new_item
            if in_old and not in_new:
                self.add("operation_removed", endpoint, "", True, f"{endpoint} was removed")
            elif in_new and not in_old:
                self.add("operation_added", endpoint, "", False, f"{endpoint} was added")
            elif in_old and in_new:
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                self.compare_parameters(endpoint, _parameters(old_item, old_op), _parameters(new_item, new_op))
                self.compare_request_body(endpoint, old_op.get("requestBody"), new_op.get("requestBody"))
                self.compare_responses(endpoint, _mapping(old_op.get("responses")), _mapping(new_op.get("responses")))

    def compare_parameters(
        self, endpoint: str, old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping]
    ) -> None:
        for key in sorted(set(old) - set(new)):
            location = "parameters." + ".".join(key)
            self.add("parameter_removed", endpoint, location, True, f"{endpoint} {key[0]} parameter {key[1]!r} was removed")
        for key in sorted(set(new) - set(old)):
            location = "parameters." + ".".join(key)
            required = _is_required(new[key])
            state = "required" if required else "optional"
            self.add(
                "parameter_added", endpoint, location, required,
                f"{endpoint} gained {state} {key[0]} parameter {key[1]!r}",
            )
        for key in sorted(set(old) & set(new)):
            location = "parameters." + ".".join(key)
            was_required, is_required = _is_required(old[key]), _is_required(new[key])
            if is_required and not was_required:
                self.add(
                    "parameter_required_added", endpoint, location, True,
                    f"{endpoint} {key[0]} parameter {key[1]!r} is now required",
                )
            elif was_required and not is_required:
                self.add(
                    "parameter_required_removed", endpoint, location, False,
                    f"{endpoint} {key[0]} parameter {key[1]!r} is no longer required",
                )
            self.compare_schema(
                endpoint, location, _mapping(old[key].get("schema")), _mapping(new[key].get("schema")), _REQUEST, frozenset()
            )

    def compare_request_body(self, endpoint: str, old: object, new: object) -> None:
        if old is None and new is None:
            return
        old_body, _ = _resolve(self.base, _mapping(old))
        new_body, _ = _resolve(self.candidate, _mapping(new))
        if new is None:
            self.add("request_body_removed", endpoint, "requestBody", True, f"{endpoint} no longer accepts a request body")
            return
        new_required = new_body.get("required") is True
        if old is None:
            state = "required" if new_required else "optional"
            self.add("request_body_added", endpoint, "requestBody", new_required, f"{endpoint} gained a {state} request body")
            return
        if new_required and old_body.get("required") is not True:
            self.add("request_body_required_added", endpoint, "requestBody", True, f"{endpoint} request body is now required")
        self.compare_content(endpoint, "requestBody", old_body, new_body, _REQUEST)

    def compare_responses(self, endpoint: str, old: Mapping, new: Mapping) -> None:
        for status in sorted(set(old) - set(new), key=str):
            location = f"responses.{status}"
            self.add("response_removed", endpoint, location, True, f"{endpoint} no longer returns status {status}")
        for status in sorted(set(new) - set(old), key=str):
            location = f"responses.{status}"
            self.add("response_added", endpoint, location, False, f"{endpoint} may now return status {status}")
        for status in sorted(set(old) & set(new), key=str):
            old_response, _ = _resolve(self.base, _mapping(old[status]))
            new_response, _ = _resolve(self.candidate, _mapping(new[status]))
            self.compare_content(endpoint, f"responses.{status}", old_response, new_response, _RESPONSE)

    def compare_content(self, endpoint: str, location: str, old: Mapping, new: Mapping, direction: str) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media_type in sorted(set(old_content) - set(new_content)):
            self.add(
                "media_type_removed", endpoint, _join(location, media_type), True,
                f"{endpoint} {location} no longer supports {media_type}",
            )
        for media_type in sorted(set(new_content) - set(old_content)):
            self.add(
                "media_type_added", endpoint, _join(location, media_type), False,
                f"{endpoint} {location} now supports {media_type}",
            )
        for media_type in sorted(set(old_content) & set(new_content)):
            old_schema = _mapping(_mapping(old_content[media_type]).get("schema"))
            new_schema = _mapping(_mapping(new_content[media_type]).get("schema"))
            self.compare_schema(endpoint, _join(location, media_type), old_schema, new_schema, direction, frozenset())

    def compare_schema(
        self,
        endpoint: str,
        location: str,
        old: Mapping,
        new: Mapping,
        direction: str,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old, old_ref = _resolve(self.base, old)
        new, new_ref = _resolve(self.candidate, new)
        if old_ref or new_ref:
            if (old_ref, new_ref) in seen:
                return
            seen = seen | {(old_ref, new_ref)}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and _canonical(old_type) != _canonical(new_type):
            self.add(
                "type_changed", endpoint, location, True,
                f"{endpoint} {location} type changed from {_canonical(old_type)} to {_canonical(new_type)}",
            )
        self.compare_enum(endpoint, location, old, new, direction)
        self.compare_properties(endpoint, location, old, new, direction, seen)

        old_items, new_items = old.get("items"), new.get("items")
        if isinstance(old_items, Mapping) and isinstance(new_items, Mapping):
            self.compare_schema(endpoint, _join(location, "[]"), old_items, new_items, direction, seen)

    def compare_enum(self, endpoint: str, location: str, old: Mapping, new: Mapping, direction: str) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is None and new_enum is None:
            return
        if new_enum is None:
            self.add(
                "enum_widened", endpoint, location, direction == _RESPONSE,
                f"{endpoint} {location} is no longer restricted to an enum",
            )
            return
        if old_enum is None:
            self.add("enum_narrowed", endpoint, location, True, f"{endpoint} {location} is now restricted to an enum")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            dropped = ", ".join(sorted(old_values - new_values))
            self.add("enum_narrowed", endpoint, location, True, f"{endpoint} {location} enum dropped {dropped}")
        if new_values - old_values:
            added = ", ".join(sorted(new_values - old_values))
            self.add(
                "enum_widened", endpoint, location, direction == _RESPONSE,
                f"{endpoint} {location} enum added {added}",
            )

    def compare_properties(
        self,
        endpoint: str,
        location: str,
        old: Mapping,
        new: Mapping,
        direction: str,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old_properties, new_properties = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        is_request = direction == _REQUEST

        for name in sorted(set(old_properties) - set(new_properties)):
            prop = _join(location, name)
            self.add("property_removed", endpoint, prop, True, f"{endpoint} {direction} property {prop} was removed")
        for name in sorted(set(new_properties) - set(old_properties)):
            prop = _join(location, name)
            required = name in new_required
            state = "required" if required else "optional"
            self.add(
                "property_added", endpoint, prop, is_request and required,
                f"{endpoint} {direction} gained {state} property {prop}",
            )
        for name in sorted(set(old_properties) & set(new_properties)):
            prop = _join(location, name)
            if name in new_required and name not in old_required:
                self.add(
                    "required_added", endpoint, prop, is_request,
                    f"{endpoint} {direction} property {prop} is now required",
                )
            elif name in old_required and name not in new_required:
                self.add(
                    "required_removed", endpoint, prop, not is_request,
                    f"{endpoint} {direction} property {prop} is no longer required",
                )
            self.compare_schema(
                endpoint, prop, _mapping(old_properties[name]), _mapping(new_properties[name]), direction, seen
            )


def _sort_key(change: ApiChange) -> tuple[str, str, str]:
    return (change.endpoint, change.location, change.kind)


def diff_openapi(base: object, candidate: object) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The published OpenAPI 3.x document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A report whose ``changes`` are sorted by endpoint, location and kind
        and whose ``has_breaking_changes`` is ``True`` when any change is
        breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a document declares an ``openapi`` version other
            than 3.x.
    """
    differ = _Differ(_check_document(base, "base"), _check_document(candidate, "candidate"))
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
