"""Canonical JSON hashing for tool-call arguments.

A robust, deterministic hash is the spine of every detection mode in
trajectory-fuse. We require:

* stable across Python runs and platforms,
* insensitive to dict key order,
* insensitive to the specific list/tuple/primitive distinction when the
  caller already normalised the payload,
* short enough to log without wrapping.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Tuple


def _normalise(value: Any) -> Any:
    """Recursively coerce ``value`` into a JSON-canonical form.

    * dicts are sorted by key;
    * lists/tuples become lists;
    * ``set``/``frozenset`` become sorted lists (with a deterministic order);
    * primitive ``None``/``bool``/``int``/``float``/``str`` pass through.

    Anything else raises :class:`TypeError` so the caller sees a clear error
    rather than a silent hash mismatch.

    Dict keys are canonicalised by ``(type name, repr)`` rather than coerced
    with ``str()``. JSON object keys are strings, so a payload with a
    non-string key cannot be represented as one — and ``str()`` would both
    merge distinct keys (``{1: 'a', '1': 'b'}`` collapsing to one entry, so
    one argument is silently lost) and make semantically different payloads
    hash identically (``{1: 'x'}`` vs ``{'1': 'x'}``). A two-element key
    keeps them distinct and keeps every entry.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        items = [
            (_key_token(k), _normalise(v)) for k, v in value.items()
        ]
        return {token: v for token, v in sorted(items, key=lambda kv: kv[0])}
    if isinstance(value, (list, tuple)):
        return [_normalise(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [_normalise(v) for v in sorted(value, key=repr)]
    raise TypeError(
        f"Cannot canonicalise value of type {type(value).__name__!r}: {value!r}"
    )


def _key_token(key: Any) -> str:
    """Return a canonical, collision-free JSON key for a dict key.

    String keys are returned unchanged so that hashes of ordinary
    all-string-key payloads stay byte-identical to previous releases —
    recorded trajectories must keep replaying against the hashes they were
    written with. Non-string keys get a ``\\x00``-prefixed type token, and a
    string key that itself starts with ``\\x00`` is escaped so it can never
    impersonate one.
    """
    if isinstance(key, str):
        return "\x00s:" + key[1:] if key.startswith("\x00") else key
    return f"\x00{type(key).__name__}:{key!r}"


def canonical_hash(payload: Any) -> str:
    """Return a short hex digest of the canonical JSON form of ``payload``.

    Two semantically equivalent payloads (modulo key order / container type)
    always produce the same hash. The digest uses SHA-1 truncated to 16 hex
    chars (64 bits of entropy — collisions astronomically unlikely for agent
    trajectory sizes).
    """
    normalised = _normalise(payload)
    encoded = json.dumps(normalised, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(encoded.encode("utf-8")).hexdigest()[:16]


def canonical_payload(payload: Any) -> Tuple[str, Any]:
    """Return ``(hash, normalised_payload)`` for debugging / inspection."""
    return canonical_hash(payload), _normalise(payload)