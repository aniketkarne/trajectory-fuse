"""Framework adapters for trajectory-fuse.

This package ships *optional* integrations with three popular agent
frameworks — **LangGraph**, the **OpenAI Agents SDK**, and
**PydanticAI** — plus a **generic** adapter that works in any Python
codebase.

Each adapter module follows the same shape:

* The module imports the framework's middleware/hook API inside a
  try/except, so importing ``trajectory_fuse.integrations.langgraph``
  without ``langgraph`` installed does **not** break the host
  application.
* A factory function (``langgraph_middleware``, ``openai_agents_middleware``,
  ``pydantic_ai_middleware``) returns the framework's middleware
  object wired to an :class:`AgentFuse`. Calling the factory when the
  framework is not installed raises :class:`FrameworkNotInstalled`
  with the exact ``pip install`` command that fixes it.
* The **generic** adapter has zero dependencies — it re-exports the
  ergonomic decorators and context-manager helpers so plain Python
  agent loops get the same idioms.

Install an adapter with the matching extra::

    pip install trajectory-fuse[langgraph]
    pip install trajectory-fuse[openai-agents]
    pip install trajectory-fuse[pydantic-ai]

or install them all at once::

    pip install trajectory-fuse[all-integrations]

The framework adapters intentionally *do not* lock in a specific
version range. We treat the framework APIs as best-effort hooks —
when the framework changes, the adapter fails at *import time* with a
clear message, not at agent-execution time.
"""

from __future__ import annotations


class FrameworkNotInstalled(ImportError):
    """Raised when a framework adapter is requested without the framework installed.

    Attributes
    ----------
    framework:
        Display name (e.g. ``"langgraph"``).
    install_hint:
        The exact ``pip install`` line that fixes it.
    """

    framework: str
    install_hint: str

    def __init__(self, framework: str, install_hint: str) -> None:
        self.framework = framework
        self.install_hint = install_hint
        ImportError.__init__(
            self,
            f"the {framework!r} framework is not installed. {install_hint}",
        )


def _hint(extra: str) -> str:
    """Return the canonical install hint for an integration extra."""
    return (
        f"Install it with `pip install trajectory-fuse[{extra}]` "
        f"or `pip install trajectory-fuse[all-integrations]`."
    )


def _repeat_within_tolerance(fuse, tool: str, args) -> bool:
    """Return True when a would-be direct repeat is covered by ``allow_repeats``.

    ``AgentFuse._is_allowed_repeat`` counts against ``self._actions[:-1]``,
    which is right for :meth:`AgentFuse.observe` — the action has already
    been appended by the time the detectors run — but drops the newest real
    action when called from a preflight, where the candidate action is not in
    the window at all. That off-by-one lets a preflight raise one call later
    than :meth:`observe` would. This walks the full window instead, so a
    preflight and the :meth:`observe` that follows it agree on the count.
    """
    from ..hashing import canonical_hash

    thresholds = getattr(fuse, "_allow_repeats", None)
    if thresholds is None:
        thresholds = fuse.config.allow_repeats
    limit = thresholds.get(tool)
    if not limit:
        return False

    target = canonical_hash(args)
    count = 1  # the candidate call itself
    for prev in reversed(fuse.history):
        if prev.tool != tool:
            break
        if canonical_hash(prev.args) != target:
            break
        count += 1
    return count <= limit


def _preflight_raises(fuse, tool: str, args, detection) -> bool:
    """Return True when an adapter must raise :class:`DeadlockDetected`.

    ``fuse.check`` runs the raw detectors and reports what *could* fire; it
    does not apply the suppression seams that :meth:`AgentFuse.observe`
    applies before raising. An adapter that raises on any non-``None``
    detection therefore blocks calls the guard itself would have let through:
    ``allow_repeats`` polling, ``progress_callback`` stagnation, and every
    ``recovery_policy`` disposition.

    Preflight stays side-effect free here. Seams that are pure configuration
    (``allowlist``, ``allow_repeats``, the presence of a
    ``progress_callback``) are evaluated directly. A ``recovery_policy`` is
    *not* resolved — resolving it invokes host hooks, which preflight must
    not do — but its presence means :meth:`observe` owns the decision, so
    preflight defers rather than pre-empting it.
    """
    from ..types import DetectionKind

    if detection is None:
        return False
    if tool in fuse.config.allowlist:
        return False
    # observe() resolves the policy before raising; a preflight that raised
    # first would deny the host its decision point.
    if getattr(fuse, "recovery_policy", None) is not None:
        return False

    if detection.kind == DetectionKind.DIRECT_REPEAT:
        return not _repeat_within_tolerance(fuse, tool, args)
    if detection.kind == DetectionKind.SEMANTIC_STAGNATION:
        return fuse.config.progress_callback is None
    return True


def langgraph_middleware(fuse, *args, **kwargs):  # pragma: no cover - re-exported
    """Factory for the LangGraph middleware. Implemented in :mod:`.langgraph_adapter`."""
    from .langgraph_adapter import langgraph_middleware as _impl

    return _impl(fuse, *args, **kwargs)


def openai_agents_middleware(fuse, *args, **kwargs):  # pragma: no cover - re-exported
    """Factory for the OpenAI Agents middleware. Implemented in :mod:`.openai_agents_adapter`."""
    from .openai_agents_adapter import openai_agents_middleware as _impl

    return _impl(fuse, *args, **kwargs)


def pydantic_ai_middleware(fuse, *args, **kwargs):  # pragma: no cover - re-exported
    """Factory for the PydanticAI middleware. Implemented in :mod:`.pydantic_ai_adapter`."""
    from .pydantic_ai_adapter import pydantic_ai_middleware as _impl

    return _impl(fuse, *args, **kwargs)


__all__ = [
    "FrameworkNotInstalled",
    "langgraph_middleware",
    "openai_agents_middleware",
    "pydantic_ai_middleware",
]
