"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
document (as parsed dicts) and returns an :class:`OpenApiDiff` holding one
:class:`ApiChange` per difference plus a ``has_breaking_changes`` verdict
suitable for a CI gate.

The supported subset is:

* ``paths`` and their HTTP operations (``get``, ``put``, ``post``, ...);
* operation and path-level ``parameters``, keyed by ``in`` and ``name``;
* ``requestBody`` media types and their schemas;
* ``responses`` status codes, their media types and schemas.

Schemas are compared on ``type``, ``enum``, ``properties`` and ``required``,
recursing into kept ``properties`` and ``items``.  Local ``$ref`` pointers
(``#/components/...``) are resolved against their own document; other refs
are left unresolved.

Whether a schema change is breaking depends on its direction.  Request
schemas (and parameter schemas) are what clients send, so a newly required
field breaks them; response schemas are what clients read, so a property
that may now be missing breaks them:

======================  ======================  ============
kind                    request                 response
======================  ======================  ============
``property_removed``    breaking                breaking
``property_added``      breaking when required  non-breaking
``required_added``      breaking                non-breaking
``required_removed``    non-breaking            breaking
``enum_narrowed``       breaking                breaking
``enum_widened``        non-breaking            non-breaking
``type_changed``        breaking                breaking
======================  ======================  ============

Removed paths, operations, parameters, media types and response status codes
are breaking, as are parameters or request bodies that become required.
Additions are non-breaking unless they are required.

Changes are sorted by path, method, location, kind in :data:`CHANGE_KINDS`
order and message, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change, in the order they are reported for one location.
CHANGE_KINDS = (
    "path_removed",
    "path_added",
    "operation_removed",
    "operation_added",
    "parameter_removed",
    "parameter_added",
    "parameter_required_added",
    "parameter_required_removed",
    "request_body_required_added",
    "request_body_required_removed",
    "response_removed",
    "response_added",
    "media_type_removed",
    "media_type_added",
    "type_changed",
    "property_removed",
    "property_added",
    "required_added",
    "required_removed",
    "enum_narrowed",
    "enum_widened",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the upper-case HTTP method, empty for path-level changes.
    ``location`` names the element inside the operation, such as
    ``parameters.query.limit``, ``requestBody[application/json].address.zip``
    or ``responses.200[application/json].items[].id``; it is empty for
    path- and operation-level changes.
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

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if not change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _pointer(document: Mapping, ref: str) -> object:
    target: object = document
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(target, Mapping) or token not in target:
            raise ValueError(f"unresolvable $ref {ref!r}")
        target = target[token]
    return target


def _resolve(value: object, document: Mapping) -> tuple[object, str | None]:
    """Follow local ``$ref`` pointers; return the target and the first ref."""
    first: str | None = None
    seen: set[str] = set()
    while isinstance(value, Mapping) and isinstance(value.get("$ref"), str) and value["$ref"].startswith("#/"):
        ref = value["$ref"]
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        first = first or ref
        value = _pointer(document, ref)
    return value, first


def _check_document(document: object, label: str) -> Mapping:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    version = document.get("openapi")
    if version is not None and not str(version).startswith("3."):
        raise ValueError(f"{label} is not an OpenAPI 3.x document (openapi: {version!r})")
    return document


def _is_required_parameter(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, op: tuple[str, str], location: str, kind: str, breaking: bool, message: str) -> None:
        path, method = op
        self.changes.append(ApiChange(path, method, location, kind, breaking, message))

    def compare_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.add((path, ""), "", "path_removed", True, f"path {path} was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.add((path, ""), "", "path_added", False, f"path {path} was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            self.compare_path_item(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def compare_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            op = (path, method.upper())
            label = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add(op, "", "operation_removed", True, f"operation {label} was removed")
            elif method in new_item and method not in old_item:
                self.add(op, "", "operation_added", False, f"operation {label} was added")
            elif method in old_item:
                self.compare_parameters(
                    op,
                    self.parameters(old_item, self.base, method),
                    self.parameters(new_item, self.candidate, method),
                )
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                self.compare_request_body(op, old_op, new_op)
                self.compare_responses(op, old_op, new_op)

    @staticmethod
    def parameters(item: Mapping, document: Mapping, method: str) -> dict[tuple[str, str], Mapping]:
        """Merge path-level and operation-level parameters, the latter winning."""
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in [*(item.get("parameters") or ()), *(_mapping(item[method]).get("parameters") or ())]:
            parameter = _mapping(_resolve(raw, document)[0])
            if "name" in parameter and "in" in parameter:
                merged[(str(parameter["in"]), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(
        self, op: tuple[str, str], old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping]
    ) -> None:
        for key in sorted(old.keys() - new.keys()):
            location = "parameters.{}.{}".format(*key)
            self.add(op, location, "parameter_removed", True, f"{key[0]} parameter {key[1]!r} was removed")
        for key in sorted(new.keys() - old.keys()):
            location = "parameters.{}.{}".format(*key)
            required = _is_required_parameter(new[key])
            state = "required" if required else "optional"
            self.add(op, location, "parameter_added", required, f"{state} {key[0]} parameter {key[1]!r} was added")
        for key in sorted(old.keys() & new.keys()):
            location = "parameters.{}.{}".format(*key)
            was, now = _is_required_parameter(old[key]), _is_required_parameter(new[key])
            if now and not was:
                self.add(op, location, "parameter_required_added", True, f"{key[0]} parameter {key[1]!r} is now required")
            elif was and not now:
                self.add(
                    op, location, "parameter_required_removed", False,
                    f"{key[0]} parameter {key[1]!r} is no longer required",
                )
            self.compare_schema(op, old[key].get("schema"), new[key].get("schema"), location, _REQUEST, frozenset())

    def compare_request_body(self, op: tuple[str, str], old_op: Mapping, new_op: Mapping) -> None:
        old_body = _mapping(_resolve(old_op.get("requestBody"), self.base)[0])
        new_body = _mapping(_resolve(new_op.get("requestBody"), self.candidate)[0])
        was, now = old_body.get("required") is True, new_body.get("required") is True
        if now and not was:
            self.add(op, "requestBody", "request_body_required_added", True, "request body is now required")
        elif was and not now:
            self.add(op, "requestBody", "request_body_required_removed", False, "request body is no longer required")
        self.compare_content(op, old_body.get("content"), new_body.get("content"), "requestBody", _REQUEST)

    def compare_responses(self, op: tuple[str, str], old_op: Mapping, new_op: Mapping) -> None:
        old_responses = {str(code): value for code, value in _mapping(old_op.get("responses")).items()}
        new_responses = {str(code): value for code, value in _mapping(new_op.get("responses")).items()}
        for code in sorted(old_responses.keys() - new_responses.keys()):
            self.add(op, f"responses.{code}", "response_removed", True, f"response {code} was removed")
        for code in sorted(new_responses.keys() - old_responses.keys()):
            self.add(op, f"responses.{code}", "response_added", False, f"response {code} was added")
        for code in sorted(old_responses.keys() & new_responses.keys()):
            old_response = _mapping(_resolve(old_responses[code], self.base)[0])
            new_response = _mapping(_resolve(new_responses[code], self.candidate)[0])
            self.compare_content(
                op, old_response.get("content"), new_response.get("content"), f"responses.{code}", _RESPONSE
            )

    def compare_content(
        self, op: tuple[str, str], old_content: object, new_content: object, location: str, direction: str
    ) -> None:
        old_media, new_media = _mapping(old_content), _mapping(new_content)
        for media in sorted(old_media.keys() - new_media.keys()):
            self.add(op, f"{location}[{media}]", "media_type_removed", True, f"{location} media type {media} was removed")
        for media in sorted(new_media.keys() - old_media.keys()):
            self.add(op, f"{location}[{media}]", "media_type_added", False, f"{location} media type {media} was added")
        for media in sorted(old_media.keys() & new_media.keys()):
            self.compare_schema(
                op,
                _mapping(old_media[media]).get("schema"),
                _mapping(new_media[media]).get("schema"),
                f"{location}[{media}]",
                direction,
                frozenset(),
            )

    def compare_schema(
        self,
        op: tuple[str, str],
        old: object,
        new: object,
        location: str,
        direction: str,
        seen: frozenset[tuple[str, str]],
    ) -> None:
        old, old_ref = _resolve(old, self.base)
        new, new_ref = _resolve(new, self.candidate)
        if old_ref and new_ref:
            if (old_ref, new_ref) in seen:
                return
            seen = seen | {(old_ref, new_ref)}
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        if old.get("type") != new.get("type"):
            self.add(
                op, location, "type_changed", True,
                f"{location} type changed from {old.get('type')!r} to {new.get('type')!r}",
            )
            return
        self.compare_enum(op, old, new, location)
        self.compare_properties(op, old, new, location, direction, seen)
        if "items" in old and "items" in new:
            self.compare_schema(op, old["items"], new["items"], f"{location}[]", direction, seen)

    def compare_enum(self, op: tuple[str, str], old: Mapping, new: Mapping, location: str) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is None and new_enum is None:
            return
        if new_enum is None:
            self.add(op, location, "enum_widened", False, f"{location} is no longer restricted to an enum")
            return
        if old_enum is None:
            self.add(op, location, "enum_narrowed", True, f"{location} is now restricted to an enum")
            return
        old_values, new_values = {repr(v) for v in old_enum}, {repr(v) for v in new_enum}
        if old_values - new_values:
            dropped = ", ".join(sorted(old_values - new_values))
            self.add(op, location, "enum_narrowed", True, f"{location} enum dropped {dropped}")
        if new_values - old_values:
            added = ", ".join(sorted(new_values - old_values))
            self.add(op, location, "enum_widened", False, f"{location} enum added {added}")

    def compare_properties(
        self,
        op: tuple[str, str],
        old: Mapping,
        new: Mapping,
        location: str,
        direction: str,
        seen: frozenset[tuple[str, str]],
    ) -> None:
        old_properties, new_properties = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        for name in sorted(old_properties.keys() - new_properties.keys()):
            child = f"{location}.{name}"
            self.add(op, child, "property_removed", True, f"{direction} property {child} was removed")
        for name in sorted(new_properties.keys() - old_properties.keys()):
            child = f"{location}.{name}"
            required = name in new_required
            state = "required" if required else "optional"
            breaking = required and direction == _REQUEST
            self.add(op, child, "property_added", breaking, f"{state} {direction} property {child} was added")
        for name in sorted(old_properties.keys() & new_properties.keys()):
            child = f"{location}.{name}"
            if name in new_required and name not in old_required:
                self.add(
                    op, child, "required_added", direction == _REQUEST,
                    f"{direction} property {child} is now required",
                )
            elif name in old_required and name not in new_required:
                self.add(
                    op, child, "required_removed", direction == _RESPONSE,
                    f"{direction} property {child} is no longer required",
                )
            self.compare_schema(op, old_properties[name], new_properties[name], child, direction, seen)


def _sort_key(change: ApiChange) -> tuple:
    return (change.path, change.method, change.location, _KIND_ORDER[change.kind], change.message)


def diff_openapi(base: object, candidate: object) -> OpenApiDiff:
    """Classify the changes from ``base`` to ``candidate``.

    Args:
        base: The current OpenAPI 3.x document, as a parsed mapping.
        candidate: The proposed document, in the same form.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a document declares a non-3.x ``openapi`` version or
            holds an unresolvable or circular local ``$ref``.
    """
    differ = _Differ(_check_document(base, "base"), _check_document(candidate, "candidate"))
    differ.compare_paths()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
