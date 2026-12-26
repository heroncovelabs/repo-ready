"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` holding one :class:`ApiChange` per difference and a
``has_breaking_changes`` gate verdict.

The comparison covers this subset of the specification:

* ``paths`` and their HTTP operations (``get``, ``post``, ...);
* operation parameters, merged with path-level parameters by ``(in, name)``;
* ``requestBody``: its ``required`` flag, media types and schemas;
* ``responses``: status codes, media types and schemas.

Schemas are walked through ``properties`` and ``items``, comparing ``type``,
``enum`` and ``required``.  Local ``$ref`` pointers (``#/components/...``)
are followed; external or cyclic references are not compared.

A change is *breaking* when clients written against the base document may
stop working with the candidate.  Breaking kinds are listed in
:data:`BREAKING_KINDS`; every other kind in :data:`CHANGE_KINDS` is additive
or relaxing and therefore non-breaking.  Enum narrowing and type changes are
breaking wherever they occur; ``required`` is only tracked for request
schemas, where newly required fields break existing callers.

Changes are sorted by path, method, location, kind and message, so the
report depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds that break backward compatibility.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_removed",
        "parameter_required",
        "request_body_required",
        "media_type_removed",
        "request_property_removed",
        "request_property_required",
        "response_removed",
        "response_property_removed",
        "enum_narrowed",
        "type_changed",
    }
)

#: Every kind of change :func:`diff_openapi` reports.
CHANGE_KINDS = BREAKING_KINDS | {
    "path_added",
    "operation_added",
    "parameter_added",
    "parameter_optional",
    "request_body_optional",
    "media_type_added",
    "request_property_added",
    "request_property_optional",
    "response_added",
    "response_property_added",
    "enum_widened",
}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the upper-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the part of the operation involved, such as
    ``parameters[query:limit]``, ``requestBody[application/json].address.zip``
    or ``responses[200][application/json].tags[]``; it is ``""`` for changes
    to the path or operation itself.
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


def _deref(
    document: Mapping, node: object, seen: frozenset[str] = frozenset()
) -> tuple[Mapping | None, frozenset[str]]:
    """Follow local ``$ref`` chains from ``node``.

    Returns the target mapping (``None`` when absent, external or cyclic) and
    the references followed so far, so recursive schemas stop expanding.
    """
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if ref in seen or not ref.startswith("#/"):
            return None, seen
        seen = seen | {ref}
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            node = node.get(token) if isinstance(node, Mapping) else None
    return (node if isinstance(node, Mapping) else None), seen


def _types(schema: Mapping) -> list[str] | None:
    declared = schema.get("type")
    if declared is None:
        return None
    return [declared] if isinstance(declared, str) else sorted(str(name) for name in declared)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, where: tuple[str, str], location: str, kind: str, detail: str) -> None:
        path, method = where
        subject = " ".join(part for part in (method, path, location) if part)
        self.changes.append(
            ApiChange(path, method, location, kind, kind in BREAKING_KINDS, f"{subject} {detail}")
        )

    def compare_paths(self) -> None:
        old_paths = self.base.get("paths") or {}
        new_paths = self.candidate.get("paths") or {}
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.add((path, ""), "", "path_removed", "was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.add((path, ""), "", "path_added", "was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            self.compare_path_item(path, old_paths[path] or {}, new_paths[path] or {})

    def compare_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            where = (path, method.upper())
            old_op, new_op = old_item.get(method), new_item.get(method)
            if old_op is None and new_op is None:
                continue
            if new_op is None:
                self.add(where, "", "operation_removed", "was removed")
            elif old_op is None:
                self.add(where, "", "operation_added", "was added")
            else:
                self.compare_parameters(where, old_item, old_op, new_item, new_op)
                self.compare_request_body(where, old_op, new_op)
                self.compare_responses(where, old_op, new_op)

    def compare_parameters(
        self, where: tuple[str, str], old_item: Mapping, old_op: Mapping, new_item: Mapping, new_op: Mapping
    ) -> None:
        old_params = _parameters(self.base, old_item, old_op)
        new_params = _parameters(self.candidate, new_item, new_op)
        for key in sorted(old_params.keys() - new_params.keys()):
            self.add(where, _parameter_location(key), "parameter_removed", "was removed")
        for key in sorted(new_params.keys() - old_params.keys()):
            if new_params[key].get("required"):
                self.add(where, _parameter_location(key), "parameter_required", "was added as required")
            else:
                self.add(where, _parameter_location(key), "parameter_added", "was added as optional")
        for key in sorted(old_params.keys() & new_params.keys()):
            old_param, new_param = old_params[key], new_params[key]
            location = _parameter_location(key)
            was_required, is_required = bool(old_param.get("required")), bool(new_param.get("required"))
            if is_required and not was_required:
                self.add(where, location, "parameter_required", "is now required")
            elif was_required and not is_required:
                self.add(where, location, "parameter_optional", "is no longer required")
            self.compare_schema(where, location, "request", old_param.get("schema"), new_param.get("schema"))

    def compare_request_body(self, where: tuple[str, str], old_op: Mapping, new_op: Mapping) -> None:
        old_body = _deref(self.base, old_op.get("requestBody"))[0] or {}
        new_body = _deref(self.candidate, new_op.get("requestBody"))[0] or {}
        was_required, is_required = bool(old_body.get("required")), bool(new_body.get("required"))
        if is_required and not was_required:
            self.add(where, "requestBody", "request_body_required", "is now required")
        elif was_required and not is_required:
            self.add(where, "requestBody", "request_body_optional", "is no longer required")
        self.compare_content(where, "requestBody", "request", old_body, new_body)

    def compare_responses(self, where: tuple[str, str], old_op: Mapping, new_op: Mapping) -> None:
        old_responses = {str(status): body for status, body in (old_op.get("responses") or {}).items()}
        new_responses = {str(status): body for status, body in (new_op.get("responses") or {}).items()}
        for status in sorted(old_responses.keys() - new_responses.keys()):
            self.add(where, f"responses[{status}]", "response_removed", "was removed")
        for status in sorted(new_responses.keys() - old_responses.keys()):
            self.add(where, f"responses[{status}]", "response_added", "was added")
        for status in sorted(old_responses.keys() & new_responses.keys()):
            old_response = _deref(self.base, old_responses[status])[0] or {}
            new_response = _deref(self.candidate, new_responses[status])[0] or {}
            self.compare_content(where, f"responses[{status}]", "response", old_response, new_response)

    def compare_content(
        self, where: tuple[str, str], location: str, direction: str, old: Mapping, new: Mapping
    ) -> None:
        old_content = old.get("content") or {}
        new_content = new.get("content") or {}
        for media in sorted(old_content.keys() - new_content.keys()):
            self.add(where, f"{location}[{media}]", "media_type_removed", "was removed")
        for media in sorted(new_content.keys() - old_content.keys()):
            self.add(where, f"{location}[{media}]", "media_type_added", "was added")
        for media in sorted(old_content.keys() & new_content.keys()):
            self.compare_schema(
                where,
                f"{location}[{media}]",
                direction,
                (old_content[media] or {}).get("schema"),
                (new_content[media] or {}).get("schema"),
            )

    def compare_schema(
        self,
        where: tuple[str, str],
        location: str,
        direction: str,
        old_node: object,
        new_node: object,
        old_seen: frozenset[str] = frozenset(),
        new_seen: frozenset[str] = frozenset(),
    ) -> None:
        old, old_seen = _deref(self.base, old_node, old_seen)
        new, new_seen = _deref(self.candidate, new_node, new_seen)
        if old is None or new is None:
            return

        old_types, new_types = _types(old), _types(new)
        if old_types is not None and new_types is not None and old_types != new_types:
            self.add(where, location, "type_changed", f"type changed from {old_types} to {new_types}")

        self.compare_enum(where, location, old, new)

        old_props = old.get("properties") or {}
        new_props = new.get("properties") or {}
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() - new_props.keys()):
            self.add(where, f"{location}.{name}", f"{direction}_property_removed", "was removed")
        for name in sorted(new_props.keys() - old_props.keys()):
            if direction == "request" and name in new_required:
                self.add(where, f"{location}.{name}", "request_property_required", "was added as required")
            else:
                self.add(where, f"{location}.{name}", f"{direction}_property_added", "was added as optional")

        kept = old_props.keys() & new_props.keys()
        if direction == "request":
            for name in sorted((new_required - old_required) & kept):
                self.add(where, f"{location}.{name}", "request_property_required", "is now required")
            for name in sorted((old_required - new_required) & kept):
                self.add(where, f"{location}.{name}", "request_property_optional", "is no longer required")

        for name in sorted(kept):
            self.compare_schema(
                where, f"{location}.{name}", direction, old_props[name], new_props[name], old_seen, new_seen
            )
        if "items" in old and "items" in new:
            self.compare_schema(where, f"{location}[]", direction, old["items"], new["items"], old_seen, new_seen)

    def compare_enum(self, where: tuple[str, str], location: str, old: Mapping, new: Mapping) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is None and new_enum is None:
            return
        if new_enum is None:
            self.add(where, location, "enum_widened", "no longer restricts values to an enum")
            return
        if old_enum is None:
            self.add(where, location, "enum_narrowed", "is now restricted to an enum")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            self.add(where, location, "enum_narrowed", f"enum dropped {', '.join(sorted(old_values - new_values))}")
        if new_values - old_values:
            self.add(where, location, "enum_widened", f"enum added {', '.join(sorted(new_values - old_values))}")


def _parameters(document: Mapping, path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    """Merge path-level and operation-level parameters keyed by ``(in, name)``."""
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (path_item.get("parameters") or (), operation.get("parameters") or ()):
        for raw in source:
            parameter = _deref(document, raw)[0]
            if parameter is not None and "name" in parameter:
                merged[(str(parameter.get("in", "")), str(parameter["name"]))] = parameter
    return merged


def _parameter_location(key: tuple[str, str]) -> str:
    return f"parameters[{key[0]}:{key[1]}]"


def _sort_key(change: ApiChange) -> tuple[str, ...]:
    return (change.path, change.method, change.location, change.kind, change.message)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the API changes from ``base`` to ``candidate``.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed OpenAPI 3.x document, as a dict.

    Returns:
        A report whose ``changes`` are sorted deterministically and whose
        ``has_breaking_changes`` is ``True`` when any change is breaking.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
