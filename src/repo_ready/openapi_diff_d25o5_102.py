"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
spec (already parsed into dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`ApiChange` per difference plus a boolean
``has_breaking_changes`` gate verdict.

The supported subset covers ``paths`` and their HTTP methods, ``parameters``
(path-level and operation-level, keyed by ``in`` and ``name``), the
``requestBody`` and ``responses`` media types, and the schemas beneath them.
Schemas are compared on ``type``, ``enum``, ``properties``, ``required`` and
``items``, recursing into nested objects and arrays.  Local ``$ref`` values
(``#/components/...``) are resolved; recursive references are visited once.

A change is *breaking* when a client written against the base spec may stop
working against the candidate:

``endpoint_removed`` (breaking) / ``endpoint_added``
    A path + method operation disappeared or appeared.
``parameter_removed`` (breaking) / ``required_parameter_added`` (breaking) /
``parameter_added``
    A parameter disappeared, or a new required or optional one appeared.
``parameter_became_required`` (breaking) / ``parameter_became_optional``
``request_body_removed`` (breaking) / ``required_request_body_added``
(breaking) / ``request_body_added``
``request_body_became_required`` (breaking) / ``request_body_became_optional``
``media_type_removed`` (breaking) / ``media_type_added``
``response_removed`` (breaking) / ``response_added``
    A response status code disappeared or appeared.
``property_removed`` (breaking) / ``required_property_added`` (breaking) /
``property_added``
    A schema property disappeared or appeared.  New properties are only
    ``required_property_added`` in requests; responses may always add fields.
``property_became_required`` / ``property_became_optional``
    Breaking when it is required in a request, or optional in a response.
``enum_narrowed`` (breaking) / ``enum_widened``
    An enum lost values (or was introduced) or gained values (or was
    dropped).  Widening a response enum is breaking, since clients may not
    handle the new values.
``type_changed`` (breaking)
    Both schemas declare a ``type`` and they differ.

Changes are sorted by path, method, location, then kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiffReport", "diff_openapi"]

#: Operation keys of an OpenAPI 3.x path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_EMPTY: Mapping = {}


@dataclass(frozen=True, order=True)
class ApiChange:
    """One difference between the base and candidate specs.

    ``method`` is upper-case.  ``location`` is empty for the operation itself
    and otherwise a dotted path inside it, such as ``parameters.query.limit``,
    ``request.application/json.owner.name`` or
    ``responses.200.application/json.items[].id``.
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
    return value if isinstance(value, Mapping) else _EMPTY


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _ref(node: object) -> str | None:
    ref = _mapping(node).get("$ref")
    return ref if isinstance(ref, str) else None


def _resolve(spec: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` chains in ``node``; unresolvable refs become ``{}``."""
    visited: set[str] = set()
    while (ref := _ref(node)) is not None:
        if ref in visited or not ref.startswith("#/"):
            return _EMPTY
        visited.add(ref)
        node = spec
        for token in ref[2:].split("/"):
            node = _mapping(node).get(token.replace("~1", "/").replace("~0", "~"))
    return _mapping(node)


def _join(location: str, name: str) -> str:
    return f"{location}.{name}" if location else name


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
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in set(base_paths) | set(candidate_paths):
            base_item = _mapping(base_paths.get(path))
            candidate_item = _mapping(candidate_paths.get(path))
            for method in HTTP_METHODS:
                base_op, candidate_op = base_item.get(method), candidate_item.get(method)
                if base_op is None and candidate_op is None:
                    continue
                self.path, self.method = path, method.upper()
                if candidate_op is None:
                    self.add("", "endpoint_removed", True, f"{self.method} {path} was removed")
                elif base_op is None:
                    self.add("", "endpoint_added", False, f"{self.method} {path} was added")
                else:
                    self.compare_parameters(
                        self.parameters(self.base, base_item, _mapping(base_op)),
                        self.parameters(self.candidate, candidate_item, _mapping(candidate_op)),
                    )
                    self.compare_request_body(_mapping(base_op), _mapping(candidate_op))
                    self.compare_responses(_mapping(base_op), _mapping(candidate_op))

    @staticmethod
    def parameters(spec: Mapping, path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Return the effective parameters keyed by ``(in, name)``; operation-level ones win."""
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in [*(path_item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter = _resolve(spec, raw)
            if "name" in parameter:
                merged[(str(parameter.get("in", "")), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(
        self, base: dict[tuple[str, str], Mapping], candidate: dict[tuple[str, str], Mapping]
    ) -> None:
        for key in set(base) | set(candidate):
            location = "parameters." + ".".join(key)
            if key not in candidate:
                self.add(location, "parameter_removed", True, f"{location} was removed")
                continue
            required = candidate[key].get("required") is True
            if key not in base:
                if required:
                    self.add(location, "required_parameter_added", True, f"required {location} was added")
                else:
                    self.add(location, "parameter_added", False, f"optional {location} was added")
                continue
            was_required = base[key].get("required") is True
            if required and not was_required:
                self.add(location, "parameter_became_required", True, f"{location} is now required")
            elif was_required and not required:
                self.add(location, "parameter_became_optional", False, f"{location} is no longer required")
            self.compare_schema(base[key].get("schema"), candidate[key].get("schema"), location, True, frozenset())

    def compare_request_body(self, base_op: Mapping, candidate_op: Mapping) -> None:
        if "requestBody" not in base_op and "requestBody" not in candidate_op:
            return
        base = _resolve(self.base, base_op.get("requestBody"))
        candidate = _resolve(self.candidate, candidate_op.get("requestBody"))
        required = candidate.get("required") is True
        if "requestBody" not in candidate_op:
            self.add("request", "request_body_removed", True, "request body was removed")
        elif "requestBody" not in base_op:
            if required:
                self.add("request", "required_request_body_added", True, "required request body was added")
            else:
                self.add("request", "request_body_added", False, "optional request body was added")
        else:
            was_required = base.get("required") is True
            if required and not was_required:
                self.add("request", "request_body_became_required", True, "request body is now required")
            elif was_required and not required:
                self.add("request", "request_body_became_optional", False, "request body is no longer required")
            self.compare_content(base, candidate, "request", True)

    def compare_responses(self, base_op: Mapping, candidate_op: Mapping) -> None:
        base = {str(code): value for code, value in _mapping(base_op.get("responses")).items()}
        candidate = {str(code): value for code, value in _mapping(candidate_op.get("responses")).items()}
        for code in set(base) | set(candidate):
            location = f"responses.{code}"
            if code not in candidate:
                self.add(location, "response_removed", True, f"response {code} was removed")
            elif code not in base:
                self.add(location, "response_added", False, f"response {code} was added")
            else:
                self.compare_content(
                    _resolve(self.base, base[code]), _resolve(self.candidate, candidate[code]), location, False
                )

    def compare_content(self, base: Mapping, candidate: Mapping, location: str, request: bool) -> None:
        base_content = _mapping(base.get("content"))
        candidate_content = _mapping(candidate.get("content"))
        for media_type in set(base_content) | set(candidate_content):
            media_location = _join(location, media_type)
            if media_type not in candidate_content:
                self.add(media_location, "media_type_removed", True, f"{media_location} was removed")
            elif media_type not in base_content:
                self.add(media_location, "media_type_added", False, f"{media_location} was added")
            else:
                self.compare_schema(
                    _mapping(base_content[media_type]).get("schema"),
                    _mapping(candidate_content[media_type]).get("schema"),
                    media_location,
                    request,
                    frozenset(),
                )

    def compare_schema(
        self,
        base_raw: object,
        candidate_raw: object,
        location: str,
        request: bool,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        refs = (_ref(base_raw), _ref(candidate_raw))
        if refs != (None, None):
            if refs in seen:
                return
            seen = seen | {refs}
        base = _resolve(self.base, base_raw)
        candidate = _resolve(self.candidate, candidate_raw)

        if "type" in base and "type" in candidate and base["type"] != candidate["type"]:
            self.add(
                location, "type_changed", True,
                f"{location} type changed from {_canonical(base['type'])} to {_canonical(candidate['type'])}",
            )
        self.compare_enum(base, candidate, location, request)
        self.compare_properties(base, candidate, location, request, seen)
        if "items" in base and "items" in candidate:
            self.compare_schema(base["items"], candidate["items"], location + "[]", request, seen)

    def compare_enum(self, base: Mapping, candidate: Mapping, location: str, request: bool) -> None:
        base_enum, candidate_enum = base.get("enum"), candidate.get("enum")
        if base_enum is None and candidate_enum is None:
            return
        if candidate_enum is None:
            self.add(location, "enum_widened", not request, f"{location} no longer restricts values to an enum")
            return
        if base_enum is None:
            self.add(location, "enum_narrowed", True, f"{location} is now restricted to an enum")
            return
        base_values = {_canonical(value) for value in base_enum}
        candidate_values = {_canonical(value) for value in candidate_enum}
        if base_values - candidate_values:
            dropped = ", ".join(sorted(base_values - candidate_values))
            self.add(location, "enum_narrowed", True, f"{location} enum dropped {dropped}")
        if candidate_values - base_values:
            added = ", ".join(sorted(candidate_values - base_values))
            self.add(location, "enum_widened", not request, f"{location} enum added {added}")

    def compare_properties(
        self,
        base: Mapping,
        candidate: Mapping,
        location: str,
        request: bool,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        for name in set(base_properties) | set(candidate_properties):
            property_location = _join(location, name)
            required, was_required = name in candidate_required, name in base_required
            if name not in candidate_properties:
                self.add(property_location, "property_removed", True, f"{property_location} was removed")
            elif name not in base_properties:
                if request and required:
                    self.add(
                        property_location, "required_property_added", True,
                        f"required {property_location} was added",
                    )
                else:
                    self.add(property_location, "property_added", False, f"{property_location} was added")
            else:
                if required and not was_required:
                    self.add(
                        property_location, "property_became_required", request,
                        f"{property_location} is now required",
                    )
                elif was_required and not required:
                    self.add(
                        property_location, "property_became_optional", not request,
                        f"{property_location} is no longer required",
                    )
                self.compare_schema(
                    base_properties[name], candidate_properties[name], property_location, request, seen
                )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` spec to the ``candidate`` spec.

    Args:
        base: The published OpenAPI 3.x document, parsed into a mapping.
        candidate: The proposed document, in the same form.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either spec is not a mapping.
    """
    for label, spec in (("base", base), ("candidate", candidate)):
        if not isinstance(spec, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(spec).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes)))
