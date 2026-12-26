"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
document (already parsed into dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`ApiChange` per difference plus a ``has_breaking_changes``
gate verdict.

The comparison covers this subset of the specification:

* ``paths``: ``endpoint_removed`` (breaking) and ``endpoint_added``.
* HTTP methods of a kept path: ``operation_removed`` (breaking) and
  ``operation_added``.
* ``parameters`` (path-level merged with operation-level, keyed by ``in`` and
  ``name``): ``parameter_removed``, ``required_parameter_added`` and
  ``parameter_now_required`` are breaking; ``optional_parameter_added`` and
  ``parameter_now_optional`` are not.  Parameter schemas are compared as
  request schemas.
* ``requestBody``: ``request_body_now_required`` (breaking),
  ``request_body_now_optional``, and its ``content`` as described below.
* ``responses``: ``response_removed`` (breaking) and ``response_added`` per
  status code, and each kept response's ``content``.
* ``content``: ``media_type_removed`` (breaking) and ``media_type_added``;
  the schemas of kept media types are compared.

Schemas are walked through ``properties`` and ``items``, resolving local
``$ref`` pointers such as ``#/components/schemas/User``.  Schema changes are
judged by direction, since clients send requests and receive responses:

=========================== ============ =============
kind                        in a request in a response
=========================== ============ =============
``property_added``          compatible   compatible
``required_property_added`` breaking     compatible
``property_removed``        compatible   breaking
``property_now_required``   breaking     compatible
``property_now_optional``   compatible   breaking
``enum_narrowed``           breaking     breaking
``enum_widened``            compatible   compatible
``type_changed``            breaking     breaking
=========================== ============ =============

Each change names the API ``path``, the upper-case HTTP ``method`` (empty for
path-level changes) and a ``location`` inside the operation such as
``requestBody/application/json/properties/address/properties/zip``.  Changes
are sorted by path, method, location and kind, so the result depends only on
the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiffReport", "diff_openapi"]

#: Operation keys of an OpenAPI 3.x path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_SCHEMA_BREAKING_KINDS = {
    "request": frozenset({"required_property_added", "property_now_required", "enum_narrowed", "type_changed"}),
    "response": frozenset({"property_removed", "property_now_optional", "enum_narrowed", "type_changed"}),
}


@dataclass(frozen=True)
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


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _ref(node: object) -> str | None:
    ref = _mapping(node).get("$ref")
    return ref if isinstance(ref, str) else None


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers; unresolvable references yield ``{}``."""
    seen: set[str] = set()
    while (ref := _ref(node)) is not None:
        if ref in seen or not ref.startswith("#/"):
            return {}
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            node = _mapping(node).get(token.replace("~1", "/").replace("~0", "~"))
    return _mapping(node)


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _parameters(document: Mapping, path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    """Merge path-level and operation-level parameters, the latter overriding."""
    merged: dict[tuple[str, str], Mapping] = {}
    for raw in [*(path_item.get("parameters") or ()), *(operation.get("parameters") or ())]:
        parameter = _resolve(document, raw)
        if "name" in parameter and "in" in parameter:
            merged[(str(parameter["in"]), str(parameter["name"]))] = parameter
    return merged


def _parameter_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, path: str, method: str, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(ApiChange(path, method, location, kind, breaking, message))

    def compare_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() - candidate_paths.keys()):
            self.add(path, "", "", "endpoint_removed", True, f"{path} was removed")
        for path in sorted(candidate_paths.keys() - base_paths.keys()):
            self.add(path, "", "", "endpoint_added", False, f"{path} was added")
        for path in sorted(base_paths.keys() & candidate_paths.keys()):
            self.compare_path_item(
                path, _resolve(self.base, base_paths[path]), _resolve(self.candidate, candidate_paths[path])
            )

    def compare_path_item(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for key in HTTP_METHODS:
            method = key.upper()
            if key in base_item and key not in candidate_item:
                self.add(path, method, "", "operation_removed", True, f"{method} {path} was removed")
            elif key in candidate_item and key not in base_item:
                self.add(path, method, "", "operation_added", False, f"{method} {path} was added")
            elif key in base_item:
                base_operation = _mapping(base_item[key])
                candidate_operation = _mapping(candidate_item[key])
                self.compare_parameters(
                    path,
                    method,
                    _parameters(self.base, base_item, base_operation),
                    _parameters(self.candidate, candidate_item, candidate_operation),
                )
                self.compare_request_body(path, method, base_operation, candidate_operation)
                self.compare_responses(path, method, base_operation, candidate_operation)

    def compare_parameters(
        self,
        path: str,
        method: str,
        base_parameters: dict[tuple[str, str], Mapping],
        candidate_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(base_parameters.keys() | candidate_parameters.keys()):
            location = f"parameters/{key[0]}/{key[1]}"
            label = f"{key[0]} parameter {key[1]!r} of {method} {path}"
            if key not in candidate_parameters:
                self.add(path, method, location, "parameter_removed", True, f"{label} was removed")
                continue
            after_required = _parameter_required(candidate_parameters[key])
            if key not in base_parameters:
                if after_required:
                    self.add(path, method, location, "required_parameter_added", True, f"required {label} was added")
                else:
                    self.add(path, method, location, "optional_parameter_added", False, f"optional {label} was added")
                continue
            before_required = _parameter_required(base_parameters[key])
            if after_required and not before_required:
                self.add(path, method, location, "parameter_now_required", True, f"{label} is now required")
            elif before_required and not after_required:
                self.add(path, method, location, "parameter_now_optional", False, f"{label} is no longer required")
            self.compare_schema(
                path,
                method,
                location,
                "request",
                base_parameters[key].get("schema"),
                candidate_parameters[key].get("schema"),
            )

    def compare_request_body(self, path: str, method: str, base_operation: Mapping, candidate_operation: Mapping) -> None:
        base_body = _resolve(self.base, base_operation.get("requestBody"))
        candidate_body = _resolve(self.candidate, candidate_operation.get("requestBody"))
        before_required = base_body.get("required") is True
        after_required = candidate_body.get("required") is True
        if after_required and not before_required:
            self.add(path, method, "requestBody", "request_body_now_required", True, f"{method} {path} now requires a request body")
        elif before_required and not after_required:
            self.add(path, method, "requestBody", "request_body_now_optional", False, f"{method} {path} no longer requires a request body")
        self.compare_content(
            path, method, "requestBody", "request", base_body.get("content"), candidate_body.get("content")
        )

    def compare_responses(self, path: str, method: str, base_operation: Mapping, candidate_operation: Mapping) -> None:
        base_responses = {str(code): value for code, value in _mapping(base_operation.get("responses")).items()}
        candidate_responses = {
            str(code): value for code, value in _mapping(candidate_operation.get("responses")).items()
        }
        for code in sorted(base_responses.keys() | candidate_responses.keys()):
            location = f"responses/{code}"
            if code not in candidate_responses:
                self.add(path, method, location, "response_removed", True, f"{method} {path} no longer returns {code}")
            elif code not in base_responses:
                self.add(path, method, location, "response_added", False, f"{method} {path} now returns {code}")
            else:
                self.compare_content(
                    path,
                    method,
                    location,
                    "response",
                    _resolve(self.base, base_responses[code]).get("content"),
                    _resolve(self.candidate, candidate_responses[code]).get("content"),
                )

    def compare_content(
        self, path: str, method: str, location: str, direction: str, base_content: object, candidate_content: object
    ) -> None:
        base_media, candidate_media = _mapping(base_content), _mapping(candidate_content)
        for media_type in sorted(base_media.keys() | candidate_media.keys()):
            media_location = f"{location}/{media_type}"
            if media_type not in candidate_media:
                self.add(path, method, media_location, "media_type_removed", True, f"{media_location} was removed")
            elif media_type not in base_media:
                self.add(path, method, media_location, "media_type_added", False, f"{media_location} was added")
            else:
                self.compare_schema(
                    path,
                    method,
                    media_location,
                    direction,
                    _mapping(base_media[media_type]).get("schema"),
                    _mapping(candidate_media[media_type]).get("schema"),
                )

    def compare_schema(
        self,
        path: str,
        method: str,
        location: str,
        direction: str,
        base_node: object,
        candidate_node: object,
        seen: frozenset[tuple[str | None, str | None]] = frozenset(),
    ) -> None:
        refs = (_ref(base_node), _ref(candidate_node))
        if refs != (None, None):
            if refs in seen:
                return
            seen = seen | {refs}
        base_schema = _resolve(self.base, base_node)
        candidate_schema = _resolve(self.candidate, candidate_node)
        breaking_kinds = _SCHEMA_BREAKING_KINDS[direction]

        def add(kind: str, at: str, message: str) -> None:
            self.add(path, method, at, kind, kind in breaking_kinds, message)

        before_type, after_type = base_schema.get("type"), candidate_schema.get("type")
        if before_type is not None and after_type is not None and before_type != after_type:
            add("type_changed", location, f"{location} type changed from {before_type} to {after_type}")

        self.compare_enum(location, base_schema.get("enum"), candidate_schema.get("enum"), add)

        base_properties = _mapping(base_schema.get("properties"))
        candidate_properties = _mapping(candidate_schema.get("properties"))
        base_required = set(base_schema.get("required") or ())
        candidate_required = set(candidate_schema.get("required") or ())
        for name in sorted(base_properties.keys() | candidate_properties.keys()):
            at = f"{location}/properties/{name}"
            if name not in candidate_properties:
                add("property_removed", at, f"{at} was removed")
            elif name not in base_properties:
                if name in candidate_required:
                    add("required_property_added", at, f"required {at} was added")
                else:
                    add("property_added", at, f"optional {at} was added")
            else:
                if name in candidate_required and name not in base_required:
                    add("property_now_required", at, f"{at} is now required")
                elif name in base_required and name not in candidate_required:
                    add("property_now_optional", at, f"{at} is no longer required")
                self.compare_schema(
                    path, method, at, direction, base_properties[name], candidate_properties[name], seen
                )

        if "items" in base_schema and "items" in candidate_schema:
            self.compare_schema(
                path, method, f"{location}/items", direction, base_schema["items"], candidate_schema["items"], seen
            )

    @staticmethod
    def compare_enum(location: str, before: object, after: object, add: Callable[[str, str, str], None]) -> None:
        if not isinstance(before, list) and not isinstance(after, list):
            return
        if not isinstance(after, list):
            add("enum_widened", location, f"{location} no longer restricts values to an enum")
            return
        if not isinstance(before, list):
            add("enum_narrowed", location, f"{location} is now restricted to an enum")
            return
        before_values = {_canonical(value) for value in before}
        after_values = {_canonical(value) for value in after}
        if before_values - after_values:
            add("enum_narrowed", location, f"{location} enum dropped {', '.join(sorted(before_values - after_values))}")
        if after_values - before_values:
            add("enum_widened", location, f"{location} enum added {', '.join(sorted(after_values - before_values))}")


def _sort_key(change: ApiChange) -> tuple[str, str, str, str]:
    return (change.path, change.method, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed OpenAPI 3.x document, as a dict.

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
